#define GLIM_ROS2

#include <glim_ext/dense_color_module.hpp>

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>

#include <glim/odometry/callbacks.hpp>
#include <glim/util/config.hpp>
#include <glim/util/logging.hpp>
#include <glim_ext/util/config_ext.hpp>

namespace glim {

// ─── helpers ──────────────────────────────────────────────────────────────────

static float pack_rgb(uint8_t r, uint8_t g, uint8_t b) {
  // PCL convention: 0x00RRGGBB stored as a float
  const uint32_t packed = (uint32_t(r) << 16) | (uint32_t(g) << 8) | uint32_t(b);
  float f;
  std::memcpy(&f, &packed, 4);
  return f;
}

static sensor_msgs::msg::PointCloud2::SharedPtr make_xyzrgb_cloud(
  const std::string& frame_id, double stamp, const std::vector<float>& data) {
  using PointField = sensor_msgs::msg::PointField;

  auto msg = std::make_shared<sensor_msgs::msg::PointCloud2>();
  msg->header.frame_id = frame_id;
  msg->header.stamp.sec = static_cast<int32_t>(stamp);
  msg->header.stamp.nanosec = static_cast<uint32_t>((stamp - std::floor(stamp)) * 1e9);
  msg->height = 1;
  msg->width = static_cast<uint32_t>(data.size() / 4);
  msg->is_dense = false;
  msg->is_bigendian = false;
  msg->point_step = 16;
  msg->row_step = msg->point_step * msg->width;

  for (const auto& [name, off] : std::initializer_list<std::pair<const char*, uint32_t>>{
         {"x", 0}, {"y", 4}, {"z", 8}, {"rgb", 12}}) {
    PointField f;
    f.name = name;
    f.offset = off;
    f.datatype = PointField::FLOAT32;
    f.count = 1;
    msg->fields.push_back(f);
  }

  msg->data.resize(msg->row_step);
  std::memcpy(msg->data.data(), data.data(), msg->data.size());

  return msg;
}

// ─── PCD writer ───────────────────────────────────────────────────────────────

static void save_pcd(const std::string& path, const std::vector<float>& data) {
  // data layout: 4 float32 per point [x, y, z, rgb_packed]
  const size_t n = data.size() / 4;
  std::ofstream f(path, std::ios::binary);
  if (!f) return;
  f << "# .PCD v0.7 - Point Cloud Data file format\n"
    << "VERSION 0.7\n"
    << "FIELDS x y z rgb\n"
    << "SIZE 4 4 4 4\n"
    << "TYPE F F F F\n"
    << "COUNT 1 1 1 1\n"
    << "WIDTH " << n << "\n"
    << "HEIGHT 1\n"
    << "VIEWPOINT 0 0 0 1 0 0 0\n"
    << "POINTS " << n << "\n"
    << "DATA binary\n";
  f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
}

// ─── Voxel filter ─────────────────────────────────────────────────────────────
// Keeps one point per voxel (first-seen wins).  data layout: 4 floats per point [x,y,z,rgb].

static std::vector<float> voxel_filter(const std::vector<float>& data, float resolution) {
  const size_t n = data.size() / 4;
  if (n == 0 || resolution <= 0.0f) return data;

  const float inv = 1.0f / resolution;

  // Pack three voxel indices into one uint64 key — good up to ±2M voxels per axis
  auto key_of = [&](size_t i) -> uint64_t {
    const auto ix = static_cast<int32_t>(std::floor(data[i * 4 + 0] * inv));
    const auto iy = static_cast<int32_t>(std::floor(data[i * 4 + 1] * inv));
    const auto iz = static_cast<int32_t>(std::floor(data[i * 4 + 2] * inv));
    return (static_cast<uint64_t>(static_cast<uint32_t>(ix)) << 42) ^
           (static_cast<uint64_t>(static_cast<uint32_t>(iy)) << 21) ^
           static_cast<uint64_t>(static_cast<uint32_t>(iz));
  };

  std::unordered_map<uint64_t, bool> seen;
  seen.reserve(n);

  std::vector<float> out;
  out.reserve(n * 4);

  for (size_t i = 0; i < n; ++i) {
    if (seen.emplace(key_of(i), true).second) {
      out.insert(out.end(), data.data() + i * 4, data.data() + i * 4 + 4);
    }
  }
  return out;
}

// ─── DenseColorModule ─────────────────────────────────────────────────────────

DenseColorModule::DenseColorModule() : stop_(false), logger_(create_module_logger("dense_color")) {
  logger_->info("initializing dense color module");

  const std::string cfg_path = GlobalConfigExt::get_config_path("config_dense_color");
  glim::Config cfg(cfg_path);

  image_topic_          = cfg.param<std::string>("dense_color", "image_topic",         "/camera/image_rect");
  camera_info_topic_    = cfg.param<std::string>("dense_color", "camera_info_topic",   "/camera/camera_info");
  image_time_tolerance_ = cfg.param<double>("dense_color",      "image_time_tolerance", 0.5);
  map_publish_interval_  = cfg.param<double>("dense_color",      "map_publish_interval",  4.0);
  map_voxel_resolution_  = static_cast<float>(cfg.param<double>("dense_color", "map_voxel_resolution", 0.05));
  pcd_save_dir_          = cfg.param<std::string>("dense_color", "pcd_save_dir",          "");

  if (!pcd_save_dir_.empty()) {
    std::filesystem::create_directories(pcd_save_dir_);
    logger_->info("PCD snapshots will be saved to {}", pcd_save_dir_);
  }

  // T_lidar_camera: [x, y, z, qx, qy, qz, qw] — camera pose in LiDAR frame
  T_lidar_camera_ = cfg.param<Eigen::Isometry3d>("dense_color", "T_lidar_camera", Eigen::Isometry3d::Identity());

  // Optional hard-coded intrinsics (overridden by camera_info on arrival)
  fx_ = cfg.param<double>("dense_color", "fx", 0.0);
  fy_ = cfg.param<double>("dense_color", "fy", 0.0);
  cx_ = cfg.param<double>("dense_color", "cx", 0.0);
  cy_ = cfg.param<double>("dense_color", "cy", 0.0);
  img_w_ = cfg.param<int>("dense_color", "image_width",  0);
  img_h_ = cfg.param<int>("dense_color", "image_height", 0);
  if (fx_ > 0 && fy_ > 0 && img_w_ > 0 && img_h_ > 0) {
    have_camera_info_ = true;
    logger_->info("using config intrinsics: {}x{} fx={:.1f} fy={:.1f} cx={:.1f} cy={:.1f}",
                  img_w_, img_h_, fx_, fy_, cx_, cy_);
  }

  OdometryEstimationCallbacks::on_new_frame.add(
    [this](const EstimationFrame::ConstPtr& f) { on_new_frame(f); });

  thread_ = std::thread([this] { backend_task(); });

  logger_->info("ready  image_topic={}", image_topic_);
}

DenseColorModule::~DenseColorModule() {
  stop_ = true;
  queue_.submit_end_of_data();
  if (thread_.joinable()) thread_.join();
}

std::vector<GenericTopicSubscription::Ptr> DenseColorModule::create_subscriptions(rclcpp::Node& node) {
  // Transient-local so late-joining subscribers (e.g. RViz) receive the last map
  map_pub_   = node.create_publisher<sensor_msgs::msg::PointCloud2>(
    "~/dense_map",   rclcpp::QoS(1).transient_local());
  frame_pub_ = node.create_publisher<sensor_msgs::msg::PointCloud2>(
    "~/dense_frame", rclcpp::SystemDefaultsQoS());

  // image_rotate publishes with best_effort (rmw_qos_profile_sensor_data).
  // TopicSubscription uses reliable QoS by default, which causes a QoS mismatch.
  // Override create_subscriber on both subscriptions to use SensorDataQoS instead.
  struct BestEffortSub : public TopicSubscription<sensor_msgs::msg::Image> {
    using TopicSubscription<sensor_msgs::msg::Image>::TopicSubscription;
    void create_subscriber(rclcpp::Node& nd) override {
      sub = nd.create_subscription<sensor_msgs::msg::Image>(
        topic, rclcpp::SensorDataQoS(),
        [this](const sensor_msgs::msg::Image::ConstSharedPtr& m) { callback(m); });
    }
  };
  struct BestEffortInfoSub : public TopicSubscription<sensor_msgs::msg::CameraInfo> {
    using TopicSubscription<sensor_msgs::msg::CameraInfo>::TopicSubscription;
    void create_subscriber(rclcpp::Node& nd) override {
      sub = nd.create_subscription<sensor_msgs::msg::CameraInfo>(
        topic, rclcpp::SensorDataQoS(),
        [this](const sensor_msgs::msg::CameraInfo::ConstSharedPtr& m) { callback(m); });
    }
  };

  auto image_sub = std::make_shared<BestEffortSub>(
    image_topic_,
    [this](const sensor_msgs::msg::Image::ConstSharedPtr& m) { on_image(m); });

  auto info_sub = std::make_shared<BestEffortInfoSub>(
    camera_info_topic_,
    [this](const sensor_msgs::msg::CameraInfo::ConstSharedPtr& m) { on_camera_info(m); });

  return {image_sub, info_sub};
}

// ─── incoming data ─────────────────────────────────────────────────────────────

void DenseColorModule::on_image(const sensor_msgs::msg::Image::ConstSharedPtr& msg) {
  std::lock_guard<std::mutex> lk(image_mutex_);
  image_buf_.push_back(msg);
  while (image_buf_.size() > kMaxImageBuf) {
    image_buf_.pop_front();
  }
}

void DenseColorModule::on_camera_info(const sensor_msgs::msg::CameraInfo::ConstSharedPtr& msg) {
  std::lock_guard<std::mutex> lk(camera_mutex_);
  if (have_camera_info_) return;  // latch — only update once

  // Use the rectified projection matrix P (row-major 3×4):
  // P = [fx  0  cx  Tx]
  //     [ 0 fy  cy  Ty]
  //     [ 0  0   1   0]
  const double fx = msg->p[0];
  const double fy = msg->p[5];

  if (fx <= 0.0 || fy <= 0.0) {
    static std::once_flag warned;
    std::call_once(warned, [&] {
      logger_->warn("camera_info P matrix has zero/invalid focal lengths (fx={:.1f} fy={:.1f}) — "
                    "hard-code intrinsics in config_dense_color.json using the fx/fy/cx/cy/image_width/image_height keys",
                    fx, fy);
    });
    return;  // don't latch — keep waiting for a valid message
  }

  fx_    = fx;
  fy_    = fy;
  cx_    = msg->p[2];
  cy_    = msg->p[6];
  img_w_ = static_cast<int>(msg->width);
  img_h_ = static_cast<int>(msg->height);
  have_camera_info_ = true;

  logger_->info("camera_info: {}x{}  fx={:.1f} fy={:.1f} cx={:.1f} cy={:.1f}",
                img_w_, img_h_, fx_, fy_, cx_, cy_);
}

void DenseColorModule::on_new_frame(const EstimationFrame::ConstPtr& frame) {
  if (!frame->raw_frame || !frame->raw_frame->raw_points) {
    static std::once_flag warned;
    std::call_once(warned, [&] {
      logger_->warn("on_new_frame: raw_frame={} raw_points={} — check keep_raw_points",
                    frame->raw_frame != nullptr,
                    frame->raw_frame && frame->raw_frame->raw_points != nullptr);
    });
    return;
  }

  static std::once_flag first;
  std::call_once(first, [&] {
    logger_->info("on_new_frame: first frame received, {} raw points", frame->raw_frame->raw_points->points.size());
  });

  // Find closest image within tolerance — hold the lock briefly
  sensor_msgs::msg::Image::ConstSharedPtr best;
  {
    std::lock_guard<std::mutex> lk(image_mutex_);
    double best_dt = image_time_tolerance_;
    for (const auto& img : image_buf_) {
      const double t = img->header.stamp.sec + img->header.stamp.nanosec * 1e-9;
      const double dt = std::abs(t - frame->stamp);
      if (dt < best_dt) {
        best_dt = dt;
        best    = img;
      }
    }
  }

  queue_.push_back({frame, best});
}

// ─── background processing ────────────────────────────────────────────────────

void DenseColorModule::backend_task() {
  auto last_pub = std::chrono::steady_clock::now();

  while (!stop_) {
    const auto item = queue_.pop_wait();
    if (!item) break;

    process_frame(item->frame, item->image);

    const auto now = std::chrono::steady_clock::now();
    if (std::chrono::duration<double>(now - last_pub).count() >= map_publish_interval_) {
      publish_map(item->frame->stamp);
      last_pub = now;
    }
  }
}

void DenseColorModule::process_frame(
  const EstimationFrame::ConstPtr& frame,
  const sensor_msgs::msg::Image::ConstSharedPtr& image) {

  const auto& raw = frame->raw_frame->raw_points;
  const size_t n = raw->points.size();
  if (n == 0) return;

  // Snapshot camera params under lock
  double fx, fy, cx, cy;
  int img_w, img_h;
  bool have_cam;
  {
    std::lock_guard<std::mutex> lk(camera_mutex_);
    fx = fx_; fy = fy_; cx = cx_; cy = cy_;
    img_w = img_w_; img_h = img_h_;
    have_cam = have_camera_info_;
  }

  // T_camera_lidar — projects LiDAR points into camera frame
  const Eigen::Isometry3d T_world_lidar  = frame->T_world_lidar;
  const Eigen::Isometry3d T_camera_lidar = T_lidar_camera_.inverse();

  // Determine how to read pixels from the image
  const uint8_t* img_data = nullptr;
  size_t img_step = 0;
  bool is_rgb = false;

  if (image && have_cam && fx > 0) {
    const std::string& enc = image->encoding;
    if (enc == "rgb8") {
      is_rgb = true; img_data = image->data.data(); img_step = image->step;
    } else if (enc == "bgr8") {
      is_rgb = false; img_data = image->data.data(); img_step = image->step;
    } else if (!encoding_warned_) {
      logger_->warn("unsupported image encoding '{}' — points will be uncolored", enc);
      encoding_warned_ = true;
    }
  }

  const float default_rgb = pack_rgb(180, 180, 180);  // neutral gray for uncolored points

  std::vector<float> frame_data;
  frame_data.reserve(n * 4);

  for (size_t i = 0; i < n; ++i) {
    const Eigen::Vector4d& p_lidar = raw->points[i];
    const Eigen::Vector4d  p_world = T_world_lidar * p_lidar;

    float rgb = default_rgb;

    if (img_data) {
      const Eigen::Vector4d p_cam = T_camera_lidar * p_lidar;
      const double z = p_cam.z();
      if (z > 0.1) {
        const double u_d = fx * p_cam.x() / z + cx;
        const double v_d = fy * p_cam.y() / z + cy;
        const int iu = static_cast<int>(std::round(u_d));
        const int iv = static_cast<int>(std::round(v_d));
        if (iu >= 0 && iu < img_w && iv >= 0 && iv < img_h) {
          const uint8_t* px = img_data + static_cast<size_t>(iv) * img_step + iu * 3;
          rgb = is_rgb ? pack_rgb(px[0], px[1], px[2])
                       : pack_rgb(px[2], px[1], px[0]);
        }
      }
    }

    frame_data.push_back(static_cast<float>(p_world.x()));
    frame_data.push_back(static_cast<float>(p_world.y()));
    frame_data.push_back(static_cast<float>(p_world.z()));
    frame_data.push_back(rgb);
  }

  if (frame_pub_ && frame_pub_->get_subscription_count() > 0) {
    frame_pub_->publish(*make_xyzrgb_cloud("map", frame->stamp, frame_data));
  }

  {
    const auto filtered = voxel_filter(frame_data, map_voxel_resolution_);
    std::lock_guard<std::mutex> lk(map_mutex_);
    map_data_.insert(map_data_.end(), filtered.begin(), filtered.end());
  }

  // Release raw points after colorization — they're no longer needed and are the
  // dominant memory consumer when keep_raw_points is true.
  // Two levels of const to strip: EstimationFrame::ConstPtr and PreprocessedFrame::ConstPtr.
  {
    using RawFrameT = std::remove_const_t<std::remove_reference_t<decltype(*frame->raw_frame)>>;
    auto& ef = const_cast<EstimationFrame&>(*frame);
    const_cast<RawFrameT&>(*ef.raw_frame).raw_points.reset();
  }
}

void DenseColorModule::publish_map(double stamp) {
  if (!map_pub_) return;

  std::vector<float> snapshot;
  {
    std::lock_guard<std::mutex> lk(map_mutex_);
    if (map_data_.empty()) return;
    snapshot = map_data_;
  }

  const auto pub_data = voxel_filter(snapshot, map_voxel_resolution_);
  map_pub_->publish(*make_xyzrgb_cloud("map", stamp, pub_data));

  if (!pcd_save_dir_.empty()) {
    char name[64];
    std::snprintf(name, sizeof(name), "/dense_map_%04d.pcd", pcd_save_count_++);
    const std::string path = pcd_save_dir_ + name;
    save_pcd(path, pub_data);
    logger_->info("published dense map: {} points  →  {}", pub_data.size() / 4, path);
  } else {
    logger_->info("published dense map: {} points", pub_data.size() / 4);
  }
}

}  // namespace glim

extern "C" glim::ExtensionModule* create_extension_module() {
  return new glim::DenseColorModule();
}
