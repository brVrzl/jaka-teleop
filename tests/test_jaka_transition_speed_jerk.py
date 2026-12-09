from __future__ import annotations

import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "native" / "jaka_servo_worker"


def test_legacy_transition_does_not_make_soft_speed_and_jerk_infeasible(
    tmp_path: Path,
) -> None:
    source = tmp_path / "legacy_transition_probe.cpp"
    binary = tmp_path / "legacy_transition_probe"
    source.write_text(
        """
#include "joint_servo_resampler.hpp"
#include <array>
#include <cassert>
#include <cmath>

int main() {
  constexpr double dt_s = 0.024;
  constexpr double soft_speed_boundary = 1.5;
  constexpr double acceleration_limit = 12.5663706144;
  constexpr double jerk_limit = 62.8318530718;

  jaka_servo::ResampledServoPoint proposed{};
  proposed.position.fill(1.0);
  const std::array<double, 6> previous_position{};
  std::array<double, 6> previous_velocity{};
  std::array<double, 6> previous_acceleration{};
  previous_velocity.fill(1.45);
  previous_acceleration.fill(10.0);

  const auto limited = jaka_servo::transition_limited_point(
      proposed, previous_position, previous_velocity,
      previous_acceleration, dt_s, acceleration_limit, jerk_limit);

  for (std::size_t joint = 0; joint < limited.position.size(); ++joint) {
    const double velocity =
        (limited.position[joint] - previous_position[joint]) / dt_s;
    const double acceleration =
        (velocity - previous_velocity[joint]) / dt_s;
    const double jerk =
        (acceleration - previous_acceleration[joint]) / dt_s;
    assert(std::isfinite(limited.position[joint]));
    assert(std::isfinite(velocity));
    assert(std::abs(velocity) > soft_speed_boundary);
    assert(std::abs(acceleration) <= acceleration_limit + 1e-12);
    assert(std::abs(jerk) <= jerk_limit + 1e-9);
  }
  return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(WORKER),
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary)], check=True)

def test_transition_uses_segment_velocity_feedforward_without_lag(
    tmp_path: Path,
) -> None:
    source = tmp_path / "legacy_transition_feedforward_probe.cpp"
    binary = tmp_path / "legacy_transition_feedforward_probe"
    source.write_text(
        """
#include "joint_servo_resampler.hpp"
#include <array>
#include <cassert>
#include <cmath>

int main() {
  constexpr double dt_s = 0.024;
  constexpr double target_velocity = 0.5;
  constexpr double acceleration_limit = 12.5663706144;
  constexpr double jerk_limit = 62.8318530718;

  std::array<double, 6> previous_position{};
  std::array<double, 6> previous_velocity{};
  std::array<double, 6> previous_acceleration{};
  jaka_servo::ResampledServoPoint proposed{};
  proposed.segment_velocity_rad_s.fill(target_velocity);

  for (int cycle = 1; cycle <= 80; ++cycle) {
    proposed.position.fill(cycle * dt_s * target_velocity);
    const auto limited = jaka_servo::transition_limited_point(
        proposed, previous_position, previous_velocity,
        previous_acceleration, dt_s, acceleration_limit, jerk_limit);
    for (std::size_t joint = 0; joint < limited.position.size(); ++joint) {
      const double velocity =
          (limited.position[joint] - previous_position[joint]) / dt_s;
      const double acceleration =
          (velocity - previous_velocity[joint]) / dt_s;
      const double jerk =
          (acceleration - previous_acceleration[joint]) / dt_s;
      assert(std::isfinite(limited.position[joint]));
      assert(std::abs(acceleration) <= acceleration_limit + 1e-12);
      assert(std::abs(jerk) <= jerk_limit + 1e-9);
      previous_position[joint] = limited.position[joint];
      previous_velocity[joint] = velocity;
      previous_acceleration[joint] = acceleration;
    }
  }

  for (std::size_t joint = 0; joint < proposed.position.size(); ++joint) {
    // One 24 ms command period of causal position delay is expected.
    assert(std::abs(proposed.position[joint] - previous_position[joint]) <
           target_velocity * dt_s + 1e-6);
    assert(std::abs(previous_velocity[joint] - target_velocity) < 0.01);
  }
  return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(WORKER),
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary)], check=True)

def test_target_segment_velocity_is_slew_limited_before_output_shaping(
    tmp_path: Path,
) -> None:
    source = tmp_path / "target_velocity_slew_probe.cpp"
    binary = tmp_path / "target_velocity_slew_probe"
    source.write_text(
        """
#include "joint_servo_resampler.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <vector>

int main() {
  constexpr std::uint64_t period_ns = 24'000'000;
  constexpr std::uint64_t first_ns = 1'000'000'000;
  constexpr double slew_limit_rad_s2 = 10.0;
  constexpr double maximum_change = slew_limit_rad_s2 * 0.024;

  std::array<double, 6> initial{};
  jaka_servo::JointServoResampler resampler(period_ns);
  resampler.configure_reference_velocity_slew(slew_limit_rad_s2);
  resampler.initialize(initial, first_ns);
  resampler.accept(initial, first_ns, 1);
  const auto hold = resampler.evaluate(first_ns + period_ns);
  resampler.commit(hold, first_ns + period_ns);

  std::vector<double> shaped_velocity;
  double destination_value = 0.0;

  for (std::uint64_t sequence = 2; sequence <= 6; ++sequence) {
    const std::uint64_t accepted_ns =
        first_ns + (sequence - 1) * period_ns;
    std::array<double, 6> destination{};
    destination_value += 0.024;
    destination.fill(destination_value);
    resampler.accept(destination, accepted_ns, sequence);
    const auto point = resampler.evaluate(accepted_ns + period_ns);
    resampler.commit(point, accepted_ns + period_ns);
    shaped_velocity.push_back(point.segment_velocity_rad_s[0]);
  }

  assert(!shaped_velocity.empty());
  assert(shaped_velocity.front() > 0.0);
  for (std::size_t index = 1; index < shaped_velocity.size(); ++index) {
    const double change =
        std::abs(shaped_velocity[index] - shaped_velocity[index - 1]);
    assert(change <= maximum_change + 1e-12);
    assert(shaped_velocity[index] >= shaped_velocity[index - 1] - 1e-12);
  }

  double previous_velocity = shaped_velocity.back();
  double minimum_after_reversal = previous_velocity;
  for (std::uint64_t sequence = 7; sequence <= 20; ++sequence) {
    const std::uint64_t accepted_ns =
        first_ns + (sequence - 1) * period_ns;
    std::array<double, 6> destination{};
    destination_value -= 0.024;
    destination.fill(destination_value);
    resampler.accept(destination, accepted_ns, sequence);
    const auto point = resampler.evaluate(accepted_ns + period_ns);
    resampler.commit(point, accepted_ns + period_ns);
    const double velocity = point.segment_velocity_rad_s[0];
    minimum_after_reversal = std::min(minimum_after_reversal, velocity);
    const double change = std::abs(velocity - previous_velocity);
    assert(change <= maximum_change + 1e-12);
    previous_velocity = velocity;
  }

  assert(minimum_after_reversal < 0.0);
  return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(WORKER),
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary)], check=True)


def test_segment_velocity_uses_latest_target_from_emitted_position(
    tmp_path: Path,
) -> None:
    source = tmp_path / "segment_velocity_source_probe.cpp"
    binary = tmp_path / "segment_velocity_source_probe"
    source.write_text(
        """
#include "joint_servo_resampler.hpp"
#include <array>
#include <cassert>
#include <cmath>

int main() {
  constexpr std::uint64_t period_ns = 24'000'000;
  constexpr std::uint64_t first_ns = 1'000'000'000;
  constexpr double expected_velocity = 0.1 / 0.024;

  std::array<double, 6> initial{};
  std::array<double, 6> superseded{};
  std::array<double, 6> latest{};
  superseded.fill(0.2);
  latest.fill(0.1);

  jaka_servo::JointServoResampler resampler(period_ns);
  resampler.initialize(initial, first_ns);
  resampler.accept(initial, first_ns, 1);
  const auto endpoint = resampler.evaluate(first_ns + period_ns);
  resampler.commit(endpoint, first_ns + period_ns);

  // The first replacement is superseded before it is evaluated.  The actual
  // executable path is still emitted=0 -> latest=0.1, while a stream-delta
  // formula incorrectly produces (0.1 - 0.2) / 0.024 = -4.1667 rad/s.
  resampler.accept(superseded, first_ns + period_ns, 2);
  resampler.accept(latest, first_ns + 2 * period_ns, 3);
  const auto point = resampler.evaluate(first_ns + 2 * period_ns);

  for (double velocity : point.segment_velocity_rad_s) {
    assert(velocity > 0.0);
    assert(std::abs(velocity - expected_velocity) < 1e-12);
  }
  return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(WORKER),
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary)], check=True)
