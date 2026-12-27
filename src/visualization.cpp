#include "nbody/visualization.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "nbody/cpu_reference.hpp"
#include "nbody/gpu_naive.hpp"
#include "nbody/physics.hpp"

namespace nbody {
namespace {

constexpr int kImageSize = 768;
constexpr std::uint32_t kBitmapHeaderBytes = 54;
constexpr std::uint32_t kPixelBytes = kImageSize * kImageSize * 3;
static_assert((kImageSize * 3) % 4 == 0, "BMP rows must be four-byte aligned");

void write_little_endian(std::ostream& file, std::uint32_t value, unsigned int bytes) {
    for (unsigned int i = 0; i < bytes; ++i) {
        file.put(static_cast<char>(value & 0xffU));
        value >>= 8U;
    }
}

void write_bitmap(const std::filesystem::path& path, const std::vector<unsigned char>& pixels) {
    std::ofstream file(path, std::ios::binary | std::ios::out);
    if (!file) {
        throw std::runtime_error("cannot create image: " + path.string());
    }
    // 24-bit uncompressed BMP with a bottom-up pixel array (BGR order).
    file.write("BM", 2);
    write_little_endian(file, kBitmapHeaderBytes + kPixelBytes, 4);
    write_little_endian(file, 0, 4);
    write_little_endian(file, kBitmapHeaderBytes, 4);
    write_little_endian(file, 40, 4);
    write_little_endian(file, kImageSize, 4);
    write_little_endian(file, kImageSize, 4);
    write_little_endian(file, 1, 2);
    write_little_endian(file, 24, 2);
    write_little_endian(file, 0, 4);
    write_little_endian(file, kPixelBytes, 4);
    for (int i = 0; i < 4; ++i) {
        write_little_endian(file, 0, 4);
    }
    file.write(reinterpret_cast<const char*>(pixels.data()), pixels.size());
    file.close();
    if (!file) {
        throw std::runtime_error("failed to write image: " + path.string());
    }
}

std::size_t write_frame(const std::filesystem::path& path, const std::vector<Particle>& particles,
                        float extent) {
    std::vector<unsigned char> pixels(kPixelBytes, 0);
    std::size_t visible = 0;
    for (const Particle& p : particles) {
        if (std::fabs(p.x) > extent || std::fabs(p.y) > extent) {
            continue;
        }
        ++visible;
        const auto x = static_cast<int>((static_cast<double>(p.x) / extent + 1.0) * 0.5 * (kImageSize - 1));
        const auto y = static_cast<int>((static_cast<double>(p.y) / extent + 1.0) * 0.5 * (kImageSize - 1));
        // Additive color makes dense overlapping particles brighter.
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const int px = x + dx;
                const int py = y + dy;
                if (px < 0 || px >= kImageSize || py < 0 || py >= kImageSize) {
                    continue;
                }
                const std::size_t offset = 3 * static_cast<std::size_t>(py * kImageSize + px);
                const bool center = dx == 0 && dy == 0;
                pixels[offset] = static_cast<unsigned char>(std::min(255, pixels[offset] + (center ? 230 : 65)));
                pixels[offset + 1] = static_cast<unsigned char>(std::min(255, pixels[offset + 1] + (center ? 160 : 40)));
                pixels[offset + 2] = static_cast<unsigned char>(std::min(255, pixels[offset + 2] + (center ? 60 : 15)));
            }
        }
    }
    write_bitmap(path, pixels);
    return visible;
}

std::filesystem::path frame_path(const std::filesystem::path& directory, std::size_t step) {
    std::ostringstream name;
    name << "frame_" << std::setfill('0') << std::setw(10) << step << ".bmp";
    return directory / name.str();
}

void write_animation(const std::filesystem::path& directory, std::size_t frames,
                     std::size_t steps, std::size_t interval, float timestep) {
    std::ofstream file(directory / "animation.html");
    file << R"html(<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>N-body simulation</title>
<style>
  body { margin: 0; background: #151b23; color: #e9eff8; font: 16px system-ui; }
  main { max-width: 768px; margin: auto; padding: 16px; }
  h1 { font-size: 20px; font-weight: 600; margin: 0 0 12px; }
  img { display: block; width: 100%; aspect-ratio: 1; background: #000; object-fit: contain; }
  .controls { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; margin-top: 12px; }
  button, select { font: inherit; padding: 8px 12px; color: inherit; background: #273548;
                   border: 1px solid #50647e; border-radius: 6px; }
  input[type=range] { flex: 1; min-width: 120px; accent-color: #6fb8ff; }
  output { display: block; font-variant-numeric: tabular-nums; margin-top: 10px; }
</style>
<main>
<h1>N-body simulation</h1>
<img id="frame" src="frame_0000000000.bmp" alt="Particle positions projected onto the x-y plane">
<div class="controls">
  <button id="play" type="button">Pause</button>
  <button id="restart" type="button">Restart</button>
  <input id="seek" type="range" min="0" value="0" aria-label="Simulation frame">
  <label>Speed <select id="speed"><option value="5">5 FPS</option><option value="10">10 FPS</option>
    <option value="20">20 FPS</option><option value="30">30 FPS</option><option value="60" selected>60 FPS</option></select></label>
</div>
<output id="status"></output>
</main>
<script>
)html";
    file << "const frameCount = " << frames << ";\n"
         << "const finalStep = " << steps << ";\n"
         << "const interval = " << interval << ";\n"
         << "const timestep = " << std::setprecision(17) << static_cast<double>(timestep) << ";\n";
    file << R"html(const frame = document.getElementById('frame');
const play = document.getElementById('play');
const seek = document.getElementById('seek');
const speed = document.getElementById('speed');
const status = document.getElementById('status');
let index = 0;
let timer = null;
seek.max = frameCount - 1;

function show(value) {
  index = value;
  const step = Math.min(index * interval, finalStep);
  frame.src = `frame_${String(step).padStart(10, '0')}.bmp`;
  seek.value = index;
  status.textContent = `Frame ${index + 1} / ${frameCount} | Step ${step} | Time ${(step * timestep).toFixed(6)}`;
}

function pause() {
  clearInterval(timer);
  timer = null;
  play.textContent = 'Play';
}

function start() {
  pause();
  play.textContent = 'Pause';
  timer = setInterval(() => show((index + 1) % frameCount), 1000 / Number(speed.value));
}

play.onclick = () => timer === null ? start() : pause();
document.getElementById('restart').onclick = () => show(0);
seek.oninput = () => { pause(); show(Number(seek.value)); };
speed.onchange = () => { if (timer !== null) start(); };
show(0);
start();
</script>
</html>
)html";
    file.close();
    if (!file) {
        throw std::runtime_error("failed to write animation.html");
    }
}

struct Energy {
    double kinetic = 0.0;
    double potential = 0.0;

    double total() const { return kinetic + potential; }
};

Energy calculate_energy(const std::vector<Particle>& particles) {
    Energy energy;
    for (std::size_t i = 0; i < particles.size(); ++i) {
        const Particle& p = particles[i];
        const double vx = p.vx, vy = p.vy, vz = p.vz;
        energy.kinetic += 0.5 * (vx * vx + vy * vy + vz * vz);
        for (std::size_t j = i + 1; j < particles.size(); ++j) {
            const double dx = static_cast<double>(particles[j].x) - p.x;
            const double dy = static_cast<double>(particles[j].y) - p.y;
            const double dz = static_cast<double>(particles[j].z) - p.z;
            // Unit masses and G=1, with the same softening as the force law.
            energy.potential -= 1.0 / std::sqrt(dx * dx + dy * dy + dz * dz + physics::kSoftening);
        }
    }
    return energy;
}

}  // namespace

void render_simulation(std::ostream& output, std::size_t particle_count,
                       std::size_t step_count, std::size_t frame_interval,
                       unsigned int block_size, const std::filesystem::path& directory,
                       float half_extent, float timestep) {
    if (particle_count == 0 || step_count == 0 || frame_interval == 0 || block_size == 0 ||
        !std::isfinite(half_extent) || half_extent <= 0.0F ||
        !std::isfinite(timestep) || timestep <= 0.0F) {
        throw std::invalid_argument("positive particle count, steps, interval, block size, finite extent and timestep required");
    }
    if (std::filesystem::exists(directory) && !std::filesystem::is_empty(directory)) {
        throw std::invalid_argument("visualization output directory must be empty: " + directory.string());
    }
    std::filesystem::create_directories(directory);

    auto particles = make_particles(particle_count);
    const double initial_total = calculate_energy(particles).total();
    std::ofstream trace(directory / "energy.csv");
    if (!trace) {
        throw std::runtime_error("cannot create energy.csv");
    }
    trace << "step,time,kinetic,potential,total,energy_change,relative_energy_drift,visible_particles\n"
          << std::setprecision(17);
    std::size_t completed = 0;
    std::size_t frames = 0;
    while (true) {
        if (!has_finite_state(particles)) {
            throw std::runtime_error("simulation produced non-finite particle data at step " + std::to_string(completed));
        }
        const auto path = frame_path(directory, completed);
        const auto visible = write_frame(path, particles, half_extent);
        const Energy energy = calculate_energy(particles);
        const double time = static_cast<double>(completed) * timestep;
        const double change = energy.total() - initial_total;
        trace << completed << ',' << time << ',' << energy.kinetic << ',' << energy.potential << ','
              << energy.total() << ',' << change << ',';
        if (initial_total != 0.0) {
            trace << change / std::abs(initial_total);
        }
        trace << ',' << visible << '\n';
        if (!trace) {
            throw std::runtime_error("failed to write energy.csv");
        }
        ++frames;
        output << "step=" << completed << " | time=" << time << " | kinetic=" << energy.kinetic
               << " | potential=" << energy.potential << " | total=" << energy.total()
               << " | visible=" << visible << '/' << particle_count
               << " | file=" << path.string() << '\n';
        if (completed == step_count) {
            break;
        }
        const auto advance = std::min(frame_interval, step_count - completed);
        auto result = run_float4_refined_gpu_with_timestep(particles, advance, block_size, timestep);
        particles = std::move(result.particles);
        completed += advance;
    }
    trace.close();
    if (!trace) {
        throw std::runtime_error("failed to close energy.csv");
    }
    write_animation(directory, frames, step_count, frame_interval, timestep);
    output << "Wrote " << frames << " frames, completing " << completed << " timesteps.\n";
    output << "Animation: " << (directory / "animation.html").string() << '\n';
}

}  // namespace nbody
