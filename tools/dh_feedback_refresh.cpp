#include <JAKAZuRobot.h>
#include <array>
#include <cstring>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
  if (argc != 2) return 64;
  JAKAZuRobot robot;
  int rc = robot.login_in(argv[1]);
  std::cout << "LOGIN=" << rc << '\n';
  if (rc != 0) return 1;
  int result = 0;
  try {
    std::array<SignInfo, 256> signals{};
    int count = static_cast<int>(signals.size());
    rc = robot.get_rs485_signal_info(signals.data(), &count);
    if (rc != 0 || count < 0 || count > 256)
      throw std::runtime_error("cannot read existing DH signal definitions");
    std::array<int, 3> matches{};
    std::array<SignInfo_simple, 3> refresh{};
    for (int i = 0; i < count; ++i) {
      const auto& value = signals[i];
      if (value.chn_id != 1 || value.sig_type != 3) continue;
      for (int j = 0; j < 3; ++j) {
        if (value.sig_addr != 0x0200 + j) continue;
        if (value.sig_name[0] == '\0' || ::strnlen(value.sig_name, sizeof(value.sig_name)) == sizeof(value.sig_name))
          throw std::runtime_error("invalid DH feedback signal name");
        ++matches[j];
        std::strncpy(refresh[j].sig_name, value.sig_name, sizeof(refresh[j].sig_name) - 1);
        refresh[j].frequency = 2;
      }
    }
    for (int j = 0; j < 3; ++j)
      if (matches[j] != 1) throw std::runtime_error("DH feedback registers must exist exactly once");
    for (const auto& value : refresh) {
      rc = robot.update_tio_rs_signal(value);
      std::cout << "REFRESH " << value.sig_name << " FREQUENCY=2 RC=" << rc << '\n';
      if (rc != 0) throw std::runtime_error("DH signal refresh failed");
    }
    std::cout << "NO_SERVO_OR_MOTION_COMMAND_SENT=1\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    result = 1;
  }
  rc = robot.login_out();
  std::cout << "LOGOUT=" << rc << '\n';
  return result != 0 || rc != 0 ? 1 : 0;
}
