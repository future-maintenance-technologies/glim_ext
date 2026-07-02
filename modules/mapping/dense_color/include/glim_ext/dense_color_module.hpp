#pragma once

#include <atomic>
#include <deque>
#include <mutex>
#include <thread>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <spdlog/spdlog.h>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include <glim/odometry/estimation_frame.hpp>
#include <glim/util/concurrent_vector.hpp>
#include <glim/util/extension_module_ros2.hpp>

namespace glim {

/**
 * @brief Dense colorized mapping extension.
 *
 * Accumulates full (non-downsampled) LiDAR scans in world-frame and
 * colorizes each point by projecting it into the nearest camera image.
 * GLIM's sparse odometry/tracking map is used unchanged; this module
 * maintains a separate dense colored map published as PointCloud2.
 *
 * Required config: glim_ext/config/config_dense_color.json
 * Topics:  ~/dense_map   — accumulated colored map (transient_local, replaced each publish)
 *          ~/dense_frame — latest frame's colored points (per-frame debug)
 */
class DenseColorModule : public ExtensionModuleROS2 {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  DenseColorModule();
  ~DenseColorModule();

  std::vector<GenericTopicSubscription::Ptr> create_subscriptions(rclcpp::Node& node) override;

private:
  // Called from odometry thread — must be non-blocking
  void on_new_frame(const EstimationFrame::ConstPtr& frame);
  void on_image(const sensor_msgs::msg::Image::ConstSharedPtr& msg);
  void on_camera_info(const sensor_msgs::msg::CameraInfo::ConstSharedPtr& msg);

  void backend_task();

  // Colorize frame's raw points and append world-frame positions+colors to map_data_
  void process_frame(const EstimationFrame::ConstPtr& frame,
                     const sensor_msgs::msg::Image::ConstSharedPtr& image);

  void publish_map(double stamp);

  // ---- Config ----
  std::string image_topic_;
  std::string camera_info_topic_;
  double image_time_tolerance_;    ///< Max |t_lidar - t_image| in seconds to attempt colorization
  double map_publish_interval_;    ///< Seconds between accumulated map publishes
  std::string pcd_save_dir_;       ///< Directory for PCD snapshots; empty = disabled
  float  map_voxel_resolution_;    ///< Voxel size for map dedup (metres); 0 = disabled
  Eigen::Isometry3d T_lidar_camera_;  ///< Camera pose in LiDAR frame [x,y,z,qx,qy,qz,qw]

  // ---- Camera model ----
  std::mutex camera_mutex_;
  bool have_camera_info_ = false;
  double fx_ = 0, fy_ = 0, cx_ = 0, cy_ = 0;
  int img_w_ = 0, img_h_ = 0;

  // ---- Image buffer ----
  std::mutex image_mutex_;
  std::deque<sensor_msgs::msg::Image::ConstSharedPtr> image_buf_;
  static constexpr size_t kMaxImageBuf = 120;  // ~4 s at 30 fps

  // ---- Frame queue (odometry thread → backend) ----
  struct PendingFrame {
    EstimationFrame::ConstPtr frame;
    sensor_msgs::msg::Image::ConstSharedPtr image;  // nullptr = no match found
  };
  ConcurrentVector<PendingFrame> queue_;

  // ---- Dense map accumulation ----
  std::mutex map_mutex_;
  std::vector<float> map_data_;  // 4 floats per point: x, y, z, rgb_as_float

  // ---- ROS ----
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr map_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr frame_pub_;

  // ---- Background thread ----
  std::atomic_bool stop_;
  std::thread thread_;

  bool encoding_warned_ = false;
  int  pcd_save_count_ = 0;

  std::shared_ptr<spdlog::logger> logger_;
};

}  // namespace glim
