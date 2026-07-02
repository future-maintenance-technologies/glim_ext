// Encoder odometry prior for GLIM.
//
// Injects the platform's known real motion (from wheel-encoder rail odometry) into GLIM's
// per-frame odometry graph as a relative-pose BetweenFactor, breaking the axial ICP degeneracy
// that collapses LiDAR odometry in a locally-symmetric tunnel.
//
// Design:
//   - Subscribe to /encoder_odom_rail (nav_msgs/Odometry). pose.position.x is the cumulative
//     signed arc length s along the rail; twist.linear.x is the forward speed vx. Both are in
//     the platform base_link frame, 1-DoF (y/z/yaw are zeroed by the publisher).
//   - For each consecutive pair of odometry frames, the inter-frame forward displacement is
//     ds = s(t_cur) - s(t_prev), obtained by interpolating the buffered s at the two frame stamps
//     (differencing the already-integrated arc length, rather than re-integrating velocity).
//   - Add a BetweenFactor<Pose3>(X(prev), X(cur)) whose translation is ds along the body-fixed
//     forward axis (forward_axis_in_imu). The direction comes from ATTITUDE (a body-fixed axis),
//     not from velocity -- deriving it from velocity would be circular with the degeneracy we fix.
//     Rotation is taken from GLIM's own IMU/LiDAR estimate and given loose noise, so the factor
//     only asserts "you moved this far forward" and lets LiDAR/IMU own attitude and lateral pose.
//   - Optionally seed the initial velocity node V(id) from the encoder for the first few frames.
//     GLIM's LOOSE initializer estimates the start velocity from LiDAR scan-matching, which in a
//     degenerate tunnel under-estimates forward speed; seeding V from the encoder repairs a
//     recording that begins mid-motion.
//
// Modelled on velocity_suppressor (callback wiring, V(id) prior) and gnss_global (ROS2
// subscription + factor injection via on_smoother_update).

#include <deque>
#include <mutex>
#include <memory>
#include <algorithm>
#include <Eigen/Core>
#include <Eigen/Geometry>

#define GLIM_ROS2

#include <spdlog/spdlog.h>

#include <gtsam/inference/Symbol.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>

#include <glim/odometry/callbacks.hpp>
#include <glim/odometry/estimation_frame.hpp>
#include <glim/util/logging.hpp>
#include <glim/util/config.hpp>
#include <glim/util/extension_module_ros2.hpp>

#include <glim_ext/util/config_ext.hpp>

#include <nav_msgs/msg/odometry.hpp>

namespace glim {

using gtsam::symbol_shorthand::V;
using gtsam::symbol_shorthand::X;

class EncoderOdomPrior : public ExtensionModuleROS2 {
public:
  EncoderOdomPrior() : logger(create_module_logger("enc_odom")) {
    logger->info("starting encoder odometry prior module");

    glim::Config config(glim::GlobalConfigExt::get_config_path("config_encoder_odom_prior"));

    encoder_topic = config.param<std::string>("encoder_odom_prior", "encoder_topic", "/encoder_odom_rail");

    // Default measured empirically from /sbg_1/imu/odometry body velocity: forward ~ +y in equinox_imu_link (z up).
    forward_axis_imu = config.param<Eigen::Vector3d>("encoder_odom_prior", "forward_axis_in_imu", Eigen::Vector3d(0.204, -0.979, 0.003));
    if (forward_axis_imu.norm() < 1e-6) {
      forward_axis_imu = Eigen::Vector3d::UnitX();
    }
    forward_axis_imu.normalize();

    trans_sigma = config.param<double>("encoder_odom_prior", "trans_sigma", 0.02);
    rot_sigma = config.param<double>("encoder_odom_prior", "rot_sigma", 1.0);
    max_time_gap = config.param<double>("encoder_odom_prior", "max_time_gap", 0.5);
    min_displacement = config.param<double>("encoder_odom_prior", "min_displacement", 1e-4);

    seed_initial_velocity = config.param<bool>("encoder_odom_prior", "seed_initial_velocity", true);
    num_seed_frames = config.param<int>("encoder_odom_prior", "num_seed_frames", 20);
    vel_seed_sigma = config.param<double>("encoder_odom_prior", "vel_seed_sigma", 0.1);

    frames_seen = 0;
    have_prev = false;
    prev_id = 0;
    prev_stamp = 0.0;
    prev_s = 0.0;
    prev_R_world_imu.setIdentity();

    using std::placeholders::_1;
    using std::placeholders::_2;
    using std::placeholders::_3;
    using std::placeholders::_4;
    OdometryEstimationCallbacks::on_new_frame.add(std::bind(&EncoderOdomPrior::on_new_frame, this, _1));
    OdometryEstimationCallbacks::on_smoother_update.add(std::bind(&EncoderOdomPrior::on_smoother_update, this, _1, _2, _3, _4));

    logger->info(
      "encoder_topic={} forward_axis_in_imu=[{:.3f}, {:.3f}, {:.3f}] trans_sigma={} rot_sigma={} seed_velocity={} num_seed_frames={}",
      encoder_topic,
      forward_axis_imu.x(),
      forward_axis_imu.y(),
      forward_axis_imu.z(),
      trans_sigma,
      rot_sigma,
      seed_initial_velocity,
      num_seed_frames);
  }

  ~EncoderOdomPrior() {}

  std::vector<GenericTopicSubscription::Ptr> create_subscriptions(rclcpp::Node& node) override {
    const auto sub = std::make_shared<TopicSubscription<nav_msgs::msg::Odometry>>(
      encoder_topic,
      [this](const nav_msgs::msg::Odometry::ConstSharedPtr msg) { encoder_callback(msg); });
    return {sub};
  }

  // ROS executor thread: buffer (stamp, s, vx).
  void encoder_callback(const nav_msgs::msg::Odometry::ConstSharedPtr& msg) {
    const double stamp = msg->header.stamp.sec + msg->header.stamp.nanosec * 1e-9;
    const double s = msg->pose.pose.position.x;   // cumulative signed arc length along the rail
    const double vx = msg->twist.twist.linear.x;  // forward speed

    std::lock_guard<std::mutex> lock(buffer_mutex);
    enc_buffer.emplace_back(stamp, s, vx);
    // Keep a generous window; drop samples older than 30 s behind the newest.
    while (enc_buffer.size() > 2 && enc_buffer.front()[0] < stamp - 30.0) {
      enc_buffer.pop_front();
    }
  }

  // Linear interpolation of (s, vx) at query stamp t. Returns false if t is not bracketed by the buffer.
  bool interp_encoder(double t, double& s_out, double& vx_out) {
    std::lock_guard<std::mutex> lock(buffer_mutex);
    if (enc_buffer.size() < 2) {
      return false;
    }
    if (t < enc_buffer.front()[0] || t > enc_buffer.back()[0]) {
      return false;
    }

    const auto it = std::lower_bound(enc_buffer.begin(), enc_buffer.end(), t, [](const Eigen::Vector3d& e, double val) { return e[0] < val; });
    if (it == enc_buffer.begin()) {
      s_out = (*it)[1];
      vx_out = (*it)[2];
      return true;
    }

    const Eigen::Vector3d& hi = *it;
    const Eigen::Vector3d& lo = *(it - 1);
    const double t0 = lo[0];
    const double t1 = hi[0];
    const double a = (t1 - t0 > 1e-9) ? (t - t0) / (t1 - t0) : 0.0;
    s_out = (1.0 - a) * lo[1] + a * hi[1];
    vx_out = (1.0 - a) * lo[2] + a * hi[2];
    return true;
  }

  // Odometry thread.
  void on_new_frame(const EstimationFrame::ConstPtr& frame) {
    pending.push_back(frame);
    process_pending();
  }

  void process_pending() {
    while (!pending.empty()) {
      const EstimationFrame::ConstPtr frame = pending.front();

      double s_cur = 0.0;
      double vx_cur = 0.0;
      if (!interp_encoder(frame->stamp, s_cur, vx_cur)) {
        // Encoder samples do not yet bracket this frame's stamp; retry on a later call.
        break;
      }

      // Repair a mid-motion recording start: seed the velocity node from the encoder for the first frames.
      if (seed_initial_velocity && frames_seen < num_seed_frames) {
        const Eigen::Vector3d v_world = frame->T_world_imu.linear() * (vx_cur * forward_axis_imu);
        const auto vel_noise = gtsam::noiseModel::Isotropic::Sigma(3, vel_seed_sigma);
        std::lock_guard<std::mutex> lock(factor_mutex);
        queued_factors.emplace_shared<gtsam::PriorFactor<gtsam::Vector3>>(V(frame->id), v_world, vel_noise);
      }

      if (have_prev) {
        const double ds = s_cur - prev_s;
        const double dt = frame->stamp - prev_stamp;

        if (dt > 0.0 && dt <= max_time_gap && std::abs(ds) >= min_displacement) {
          // Relative translation in the PREVIOUS IMU body frame: known distance along the body-fixed forward axis.
          const Eigen::Vector3d t_rel = ds * forward_axis_imu;
          // Rotation: trust GLIM's IMU/LiDAR estimate (given loose noise below).
          const Eigen::Matrix3d R_rel = prev_R_world_imu.transpose() * frame->T_world_imu.linear();
          const gtsam::Rot3 rot_rel(R_rel);
          const gtsam::Point3 trans_rel(t_rel);
          const gtsam::Pose3 rel_pose(rot_rel, trans_rel);

          // GTSAM Pose3 tangent order is [rot(3), trans(3)]: loose on rotation, tight on translation.
          gtsam::Vector6 sigmas;
          sigmas << rot_sigma, rot_sigma, rot_sigma, trans_sigma, trans_sigma, trans_sigma;
          const auto noise = gtsam::noiseModel::Diagonal::Sigmas(sigmas);

          if (frame->id % 10 == 0) {
            logger->info("frame {} dt={:.3f}s ds={:.3f}m s_cur={:.2f} vx={:.2f} |t_rel|={:.3f}", frame->id, dt, ds, s_cur, vx_cur, t_rel.norm());
          }

          std::lock_guard<std::mutex> lock(factor_mutex);
          queued_factors.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(X(prev_id), X(frame->id), rel_pose, noise);
        } else if (dt > max_time_gap) {
          logger->warn("encoder gap dt={:.3f}s > max_time_gap={:.3f}s; skipping between-factor at frame {}", dt, max_time_gap, frame->id);
        }
      }

      prev_id = frame->id;
      prev_stamp = frame->stamp;
      prev_s = s_cur;
      prev_R_world_imu = frame->T_world_imu.linear();
      have_prev = true;
      frames_seen++;
      pending.pop_front();
    }
  }

  void on_smoother_update(
    gtsam_points::IncrementalFixedLagSmootherExtWithFallback& smoother,
    gtsam::NonlinearFactorGraph& new_factors,
    gtsam::Values& new_values,
    std::map<std::uint64_t, double>& new_stamps) {
    //
    std::lock_guard<std::mutex> lock(factor_mutex);
    if (queued_factors.empty()) {
      return;
    }
    new_factors.add(queued_factors);
    queued_factors.resize(0);
  }

private:
  // Params
  std::string encoder_topic;
  Eigen::Vector3d forward_axis_imu;
  double trans_sigma;
  double rot_sigma;
  double max_time_gap;
  double min_displacement;

  bool seed_initial_velocity;
  int num_seed_frames;
  double vel_seed_sigma;

  // Encoder sample buffer (stamp, s, vx), written by the ROS thread.
  std::mutex buffer_mutex;
  std::deque<Eigen::Vector3d> enc_buffer;

  // Odometry-thread state.
  std::deque<EstimationFrame::ConstPtr> pending;
  bool have_prev;
  long prev_id;
  double prev_stamp;
  double prev_s;
  Eigen::Matrix3d prev_R_world_imu;
  int frames_seen;

  // Factors queued for the next smoother update.
  std::mutex factor_mutex;
  gtsam::NonlinearFactorGraph queued_factors;

  std::shared_ptr<spdlog::logger> logger;
};

}  // namespace glim

extern "C" glim::ExtensionModule* create_extension_module() {
  return new glim::EncoderOdomPrior();
}
