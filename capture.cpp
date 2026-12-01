#include <gz/msgs/image.pb.h>
#include <gz/transport/Node.hh>
#include <gz/transport/WaitHelpers.hh>

#include <array>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <string>

int main(int argc, char **argv)
{
  const bool continuous = argc == 3 && std::string(argv[2]) == "--continuous";
  if (argc != 2 && !continuous) {
    std::cerr << "Usage: capture OUTPUT_DIRECTORY [--continuous]\n";
    return 2;
  }

  const std::filesystem::path output(argv[1]);
  std::filesystem::create_directories(output);
  const std::array<std::string, 4> names{"northwest", "northeast", "southwest", "southeast"};
  std::mutex mutex;
  std::condition_variable ready;
  std::array<bool, 4> saved{};
  size_t remaining = names.size();
  gz::transport::Node node;

  for (size_t i = 0; i < names.size(); ++i) {
    const std::string topic = "/tea_survey/" + names[i] + "/rgb";
    std::function<void(const gz::msgs::Image &)> capture = [&, i](const gz::msgs::Image &image) {
      const size_t row_bytes = image.width() * 3;
      if (image.pixel_format_type() != gz::msgs::RGB_INT8 ||
          image.step() < row_bytes ||
          image.data().size() < static_cast<size_t>(image.step()) * image.height()) {
        return;
      }

      std::lock_guard<std::mutex> lock(mutex);
      if (saved[i] && !continuous) {
        return;
      }
      const auto final = output / (names[i] + (continuous ? ".live" : ".ppm"));
      const auto temporary = output / (names[i] + ".tmp");
      std::ofstream out(temporary, std::ios::binary);
      if (continuous) {
        const auto &stamp = image.header().stamp();
        out << stamp.sec() << " " << stamp.nsec() << "\n";
      }
      out << "P6\n" << image.width() << " " << image.height() << "\n255\n";
      for (size_t y = 0; y < image.height(); ++y) {
        out.write(image.data().data() + y * image.step(), row_bytes);
      }
      out.close();
      std::error_code error;
      if (out) {
        std::filesystem::rename(temporary, final, error);
      }
      if (out && !error && !saved[i]) {
        saved[i] = true;
        --remaining;
        std::cout << names[i] << " Gazebo RGB frame "
                  << image.width() << "x" << image.height() << std::endl;
        ready.notify_one();
      }
    };
    if (!node.Subscribe(topic, capture)) {
      std::cerr << "Could not subscribe to " << topic << "\n";
      return 1;
    }
  }

  if (continuous) {
    gz::transport::waitForShutdown();
    return 0;
  }
  std::unique_lock<std::mutex> lock(mutex);
  if (!ready.wait_for(lock, std::chrono::seconds(40), [&] { return remaining == 0; })) {
    std::cerr << "Timed out waiting for " << remaining << " camera frame(s)\n";
    return 1;
  }
  return 0;
}
