// Encoder / fused-odometry prior for GLIM.
//
// Injects the platform's known real motion into GLIM's per-frame odometry graph as a relative-pose
// BetweenFactor, breaking the axial ICP degeneracy that collapses LiDAR odometry in a symmetric tunnel.
//
// TWO MODES (selected by config):
//
//  A) ODOM mode (odom_topic set; default, uses the robot_localization EKF /odometry/filtered).
//     The EKF fuses encoder distance + IMU gyro/gravity into a full 6-DoF pose in `odom`, GPS-denied
//     (works in tunnels; SBG /sbg_1/imu/odometry does NOT, it needs GPS). We take the EKF RELATIVE pose
//     between consecutive LiDAR frame stamps and inject it as a full BetweenFactor<Pose3> — bringing in
//     BOTH the along-track distance (fixes under-tracking) and the gravity-locked orientation (fixes the
//     pitch/z drift that plagued the translation-only encoder mode).
//     The EKF pose is base_link-in-odom; GLIM's X() are IMU-in-world. The rigid base<->IMU extrinsic
//     A (= base axes expressed in the IMU frame) maps the relative motion: dI = A * dB * A^-1.
//     A is built from two measured axes (forward_axis_in_imu = base +x, up_axis_in_imu = base +z);
//     the nominal URDF mount is unreliable here (calibrated T_lidar_imu != nominal).
//
//  B) ENCODER mode (odom_topic empty). Legacy: translation-only BetweenFactor = ds * forward_axis_in_imu
//     (anisotropic noise, tight forward / loose perpendicular) + optional V(id) velocity seed. Kept for
//     reference; it plateaus at ~70% because it has no orientation info (see HANDOFF).
//
// Modelled on velocity_suppressor (callback wiring) and gnss_global (ROS2 sub + factor injection).

#include <cmath>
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
#include <gtsam/linear/NoiseModel.h>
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

// A buffered external odometry pose sample.
struct OdomSample {
  double stamp;
  Eigen::Vector3d p;
  Eigen::Quaterniond q;
};

class EncoderOdomPrior : public ExtensionModuleROS2 {
public:
  EncoderOdomPrior() : logger(create_module_logger("enc_odom")) {
    logger->info("starting encoder/odom prior module");

    glim::Config config(glim::GlobalConfigExt::get_config_path("config_encoder_odom_prior"));

    // Base +x expressed in the IMU (equinox_imu_link) frame == direction of increasing encoder s
    // == EKF base +x direction. Measured empirically (see HANDOFF); URDF mount is unreliable.
    forward_axis_imu = param_vec3(config, "forward_axis_in_imu", Eigen::Vector3d(0.204, -0.979, 0.003));
    forward_axis_imu = safe_normalize(forward_axis_imu, Eigen::Vector3d::UnitX());
    // Base +z (up) expressed in the IMU frame. Measured from mean accelerometer (gravity).
    up_axis_imu = param_vec3(config, "up_axis_in_imu", Eigen::Vector3d(0.0, 0.0, 1.0));
    up_axis_imu = safe_normalize(up_axis_imu, Eigen::Vector3d::UnitZ());

    // Build A = [base_x | base_y | base_z] in IMU coords (orthonormal, right-handed: y = z x x).
    Eigen::Vector3d ax = forward_axis_imu;
    Eigen::Vector3d az = (up_axis_imu - up_axis_imu.dot(ax) * ax);
    az = safe_normalize(az, Eigen::Vector3d::UnitZ());
    Eigen::Vector3d ay = az.cross(ax).normalized();
    A_base_in_imu.setIdentity();
    A_base_in_imu.linear().col(0) = ax;
    A_base_in_imu.linear().col(1) = ay;
    A_base_in_imu.linear().col(2) = az;

    odom_topic = config.param<std::string>("encoder_odom_prior", "odom_topic", "/odometry/filtered");
    encoder_topic = config.param<std::string>("encoder_odom_prior", "encoder_topic", "/encoder_odom_rail");
    use_odom = !odom_topic.empty();

    // ODOM-mode noise (full 6-DoF relative pose from the EKF).
    odom_trans_sigma = config.param<double>("encoder_odom_prior", "odom_trans_sigma", 0.05);
    odom_rot_sigma = config.param<double>("encoder_odom_prior", "odom_rot_sigma", 0.05);
    {
      gtsam::Vector6 s;
      s << odom_rot_sigma, odom_rot_sigma, odom_rot_sigma, odom_trans_sigma, odom_trans_sigma, odom_trans_sigma;
      odom_noise = gtsam::noiseModel::Diagonal::Sigmas(s);
    }

    // ENCODER-mode noise (anisotropic translation-only) — legacy.
    trans_sigma = config.param<double>("encoder_odom_prior", "trans_sigma", 0.02);
    trans_sigma_forward = config.param<double>("encoder_odom_prior", "trans_sigma_forward", trans_sigma);
    trans_sigma_perp = config.param<double>("encoder_odom_prior", "trans_sigma_perp", 1.0);
    rot_sigma = config.param<double>("encoder_odom_prior", "rot_sigma", 1.0);
    {
      const Eigen::Vector3d f = forward_axis_imu;
      Eigen::Matrix3d tc = trans_sigma_perp * trans_sigma_perp * Eigen::Matrix3d::Identity() +
                           (trans_sigma_forward * trans_sigma_forward - trans_sigma_perp * trans_sigma_perp) * (f * f.transpose());
      Eigen::Matrix<double, 6, 6> cov = Eigen::Matrix<double, 6, 6>::Zero();
      cov.block<3, 3>(0, 0) = rot_sigma * rot_sigma * Eigen::Matrix3d::Identity();
      cov.block<3, 3>(3, 3) = tc;
      between_noise = gtsam::noiseModel::Gaussian::Covariance(cov);
    }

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

    if (use_odom) {
      logger->info(
        "ODOM mode: topic={} odom_trans_sigma={} odom_rot_sigma={} A_base_in_imu.det={:.3f}",
        odom_topic, odom_trans_sigma, odom_rot_sigma, A_base_in_imu.linear().determinant());
    } else {
      logger->info(
        "ENCODER mode: topic={} fwd=[{:.3f},{:.3f},{:.3f}] trans_sigma_forward={} trans_sigma_perp={}",
        encoder_topic, forward_axis_imu.x(), forward_axis_imu.y(), forward_axis_imu.z(), trans_sigma_forward, trans_sigma_perp);
    }
  }

  ~EncoderOdomPrior() {}

  std::vector<GenericTopicSubscription::Ptr> create_subscriptions(rclcpp::Node& node) override {
    if (use_odom) {
      const auto sub = std::make_shared<TopicSubscription<nav_msgs::msg::Odometry>>(
        odom_topic, [this](const nav_msgs::msg::Odometry::ConstSharedPtr msg) { odom_callback(msg); });
      return {sub};
    }
    const auto sub = std::make_shared<TopicSubscription<nav_msgs::msg::Odometry>>(
      encoder_topic, [this](const nav_msgs::msg::Odometry::ConstSharedPtr msg) { encoder_callback(msg); });
    return {sub};
  }

  static double stamp_of(const nav_msgs::msg::Odometry& m) { return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9; }

  // ODOM mode: buffer full poses.
  void odom_callback(const nav_msgs::msg::Odometry::ConstSharedPtr& msg) {
    OdomSample s;
    s.stamp = stamp_of(*msg);
    const auto& p = msg->pose.pose.position;
    const auto& o = msg->pose.pose.orientation;
    s.p = Eigen::Vector3d(p.x, p.y, p.z);
    s.q = Eigen::Quaterniond(o.w, o.x, o.y, o.z).normalized();
    std::lock_guard<std::mutex> lock(buffer_mutex);
    odom_buffer.push_back(s);
    while (odom_buffer.size() > 2 && odom_buffer.front().stamp < s.stamp - 30.0) {
      odom_buffer.pop_front();
    }
  }

  // Interpolate the buffered odom pose at query stamp t (lerp position, slerp orientation).
  bool interp_pose(double t, Eigen::Isometry3d& T_out) {
    std::lock_guard<std::mutex> lock(buffer_mutex);
    if (odom_buffer.size() < 2) return false;
    if (t < odom_buffer.front().stamp || t > odom_buffer.back().stamp) return false;
    const auto it = std::lower_bound(odom_buffer.begin(), odom_buffer.end(), t, [](const OdomSample& e, double val) { return e.stamp < val; });
    const OdomSample& hi = *it;
    if (it == odom_buffer.begin()) {
      T_out.setIdentity();
      T_out.linear() = hi.q.toRotationMatrix();
      T_out.translation() = hi.p;
      return true;
    }
    const OdomSample& lo = *(it - 1);
    const double a = (hi.stamp - lo.stamp > 1e-9) ? (t - lo.stamp) / (hi.stamp - lo.stamp) : 0.0;
    T_out.setIdentity();
    T_out.linear() = lo.q.slerp(a, hi.q).toRotationMatrix();
    T_out.translation() = (1.0 - a) * lo.p + a * hi.p;
    return true;
  }

  // ENCODER mode: buffer (stamp, s, vx).
  void encoder_callback(const nav_msgs::msg::Odometry::ConstSharedPtr& msg) {
    const double stamp = stamp_of(*msg);
    const double s = msg->pose.pose.position.x;
    const double vx = msg->twist.twist.linear.x;
    std::lock_guard<std::mutex> lock(buffer_mutex);
    enc_buffer.emplace_back(stamp, s, vx);
    while (enc_buffer.size() > 2 && enc_buffer.front()[0] < stamp - 30.0) {
      enc_buffer.pop_front();
    }
  }

  bool interp_encoder(double t, double& s_out, double& vx_out) {
    std::lock_guard<std::mutex> lock(buffer_mutex);
    if (enc_buffer.size() < 2) return false;
    if (t < enc_buffer.front()[0] || t > enc_buffer.back()[0]) return false;
    const auto it = std::lower_bound(enc_buffer.begin(), enc_buffer.end(), t, [](const Eigen::Vector3d& e, double val) { return e[0] < val; });
    if (it == enc_buffer.begin()) {
      s_out = (*it)[1];
      vx_out = (*it)[2];
      return true;
    }
    const Eigen::Vector3d& hi = *it;
    const Eigen::Vector3d& lo = *(it - 1);
    const double a = (hi[0] - lo[0] > 1e-9) ? (t - lo[0]) / (hi[0] - lo[0]) : 0.0;
    s_out = (1.0 - a) * lo[1] + a * hi[1];
    vx_out = (1.0 - a) * lo[2] + a * hi[2];
    return true;
  }

  // Odometry thread.
  void on_new_frame(const EstimationFrame::ConstPtr& frame) {
    pending.push_back(frame);
    if (use_odom) {
      process_pending_odom();
    } else {
      process_pending_encoder();
    }
  }

  // ODOM mode: full relative-pose BetweenFactor from the EKF, mapped base->IMU.
  void process_pending_odom() {
    while (!pending.empty()) {
      const EstimationFrame::ConstPtr frame = pending.front();
      Eigen::Isometry3d B_cur;
      if (!interp_pose(frame->stamp, B_cur)) break;  // EKF not yet available for this stamp

      if (have_prev) {
        const double dt = frame->stamp - prev_stamp;
        if (dt > 0.0 && dt <= max_time_gap) {
          const Eigen::Isometry3d dB = prev_B.inverse() * B_cur;             // base relative motion
          const Eigen::Isometry3d dI = A_base_in_imu * dB * A_base_in_imu.inverse();  // -> IMU frame
          if (dI.translation().norm() >= min_displacement) {
            const gtsam::Rot3 dI_rot(dI.linear());
            const gtsam::Point3 dI_trans(dI.translation());
            const gtsam::Pose3 rel_pose(dI_rot, dI_trans);
            if (frame->id % 10 == 0) {
              const double ang = Eigen::AngleAxisd(dI.linear()).angle();
              logger->info("frame {} dt={:.3f}s |dI.t|={:.3f}m dI.rot={:.2f}deg", frame->id, dt, dI.translation().norm(), ang * 180.0 / M_PI);
            }
            std::lock_guard<std::mutex> lock(factor_mutex);
            queued_factors.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(X(prev_id), X(frame->id), rel_pose, odom_noise);
          }
        } else if (dt > max_time_gap) {
          logger->warn("odom gap dt={:.3f}s > max_time_gap; skipping between-factor at frame {}", dt, frame->id);
        }
      }

      prev_id = frame->id;
      prev_stamp = frame->stamp;
      prev_B = B_cur;
      have_prev = true;
      frames_seen++;
      pending.pop_front();
    }
  }

  // ENCODER mode (legacy translation-only).
  void process_pending_encoder() {
    while (!pending.empty()) {
      const EstimationFrame::ConstPtr frame = pending.front();
      double s_cur = 0.0, vx_cur = 0.0;
      if (!interp_encoder(frame->stamp, s_cur, vx_cur)) break;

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
          const Eigen::Vector3d t_rel = ds * forward_axis_imu;
          const Eigen::Matrix3d R_rel = prev_R_world_imu.transpose() * frame->T_world_imu.linear();
          const gtsam::Rot3 enc_rot(R_rel);
          const gtsam::Point3 enc_trans(t_rel);
          const gtsam::Pose3 rel_pose(enc_rot, enc_trans);
          std::lock_guard<std::mutex> lock(factor_mutex);
          queued_factors.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(X(prev_id), X(frame->id), rel_pose, between_noise);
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
    if (queued_factors.empty()) return;
    new_factors.add(queued_factors);
    queued_factors.resize(0);
  }

private:
  static Eigen::Vector3d param_vec3(const glim::Config& c, const std::string& name, const Eigen::Vector3d& def) {
    return c.param<Eigen::Vector3d>("encoder_odom_prior", name, def);
  }
  static Eigen::Vector3d safe_normalize(const Eigen::Vector3d& v, const Eigen::Vector3d& fallback) {
    return (v.norm() < 1e-6) ? fallback : v.normalized();
  }

  // Params / extrinsic
  std::string odom_topic;
  std::string encoder_topic;
  bool use_odom;
  Eigen::Vector3d forward_axis_imu;   // base +x in IMU
  Eigen::Vector3d up_axis_imu;        // base +z in IMU
  Eigen::Isometry3d A_base_in_imu;    // base axes expressed in IMU (rotation-only extrinsic)

  double odom_trans_sigma;
  double odom_rot_sigma;
  double trans_sigma, trans_sigma_forward, trans_sigma_perp, rot_sigma;
  double max_time_gap, min_displacement;
  bool seed_initial_velocity;
  int num_seed_frames;
  double vel_seed_sigma;

  gtsam::SharedNoiseModel odom_noise;
  gtsam::SharedNoiseModel between_noise;

  // Buffers
  std::mutex buffer_mutex;
  std::deque<OdomSample> odom_buffer;
  std::deque<Eigen::Vector3d> enc_buffer;  // (stamp, s, vx)

  // Odometry-thread state
  std::deque<EstimationFrame::ConstPtr> pending;
  bool have_prev;
  long prev_id;
  double prev_stamp;
  double prev_s;
  Eigen::Isometry3d prev_B;
  Eigen::Matrix3d prev_R_world_imu;
  int frames_seen;

  std::mutex factor_mutex;
  gtsam::NonlinearFactorGraph queued_factors;

  std::shared_ptr<spdlog::logger> logger;
};

}  // namespace glim

extern "C" glim::ExtensionModule* create_extension_module() {
  return new glim::EncoderOdomPrior();
}
