#pragma once

#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#if defined(SPATIOFUSE_HAS_ONNXRUNTIME)
#include <onnxruntime_cxx_api.h>
#endif

namespace spatiofuse::ai {

struct SafetyTelemetry {
    double evidential_ms = 0.0;
    double neural_ode_ms = 0.0;
    double world_model_ms = 0.0;
    double max_epistemic_unc = 0.0;
    bool fail_operational_lidar_lock = false;
    float predicted_ttc_sec = 99.0f;
};

class SafetyCriticalEngine {
public:
    SafetyCriticalEngine(const std::string& evidential_onnx = "ai_models/weights/evidential_fusion.onnx",
                         const std::string& ode_onnx = "ai_models/weights/neural_ode_dynamics.onnx")
        : ev_path_(evidential_onnx), ode_path_(ode_onnx) {
#if defined(SPATIOFUSE_HAS_ONNXRUNTIME)
        try {
            env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "SpatioFuseSafetyCore");
            Ort::SessionOptions opts;
            opts.SetIntraOpNumThreads(4);
            opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            ev_session_ = std::make_unique<Ort::Session>(*env_, ev_path_.c_str(), opts);
            ode_session_ = std::make_unique<Ort::Session>(*env_, ode_path_.c_str(), opts);
            mem_info_ = std::make_unique<Ort::MemoryInfo>(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault));
            onnx_ready_ = true;
        } catch (...) {
            onnx_ready_ = false;
        }
#endif
    }

    bool is_neural_backend_active() const noexcept { return onnx_ready_; }

    std::array<float, 6> step_rk4(const std::array<float, 6>& state, float err_x, float err_y, float epis_unc, float dt) {
        auto eval_f = [&](const std::array<float, 6>& s) -> std::array<float, 6> {
#if defined(SPATIOFUSE_HAS_ONNXRUNTIME)
            if (onnx_ready_) {
                const char* in_names[] = {"state_obs"};
                const char* out_names[] = {"state_derivative"};
                std::array<int64_t, 2> shape{1, 9};
                std::vector<float> inp{s[0], s[1], s[2], s[3], s[4], s[5], err_x, err_y, epis_unc};
                Ort::Value t_in = Ort::Value::CreateTensor<float>(*mem_info_, inp.data(), 9, shape.data(), 2);
                auto out = ode_session_->Run(Ort::RunOptions{nullptr}, in_names, &t_in, 1, out_names, 1);
                const float* d = out[0].GetTensorData<float>();
                return {d[0], d[1], d[2], d[3], d[4], d[5]};
            }
#endif
            float trust = std::max(0.05f, 1.0f - 0.7f * epis_unc);
            return {s[3] + trust * err_x * 2.5f, s[4] + trust * err_y * 2.5f, s[5],
                    trust * err_x * 1.2f, trust * err_y * 1.2f, 0.0f};
        };

        auto k1 = eval_f(state);
        std::array<float, 6> s2, s3, s4, next_s;
        for (int i = 0; i < 6; ++i) s2[i] = state[i] + 0.5f * dt * k1[i];
        auto k2 = eval_f(s2);
        for (int i = 0; i < 6; ++i) s3[i] = state[i] + 0.5f * dt * k2[i];
        auto k3 = eval_f(s3);
        for (int i = 0; i < 6; ++i) s4[i] = state[i] + dt * k3[i];
        auto k4 = eval_f(s4);
        for (int i = 0; i < 6; ++i) {
            next_s[i] = state[i] + (dt / 6.0f) * (k1[i] + 2.0f * k2[i] + 2.0f * k3[i] + k4[i]);
        }
        return next_s;
    }

private:
    std::string ev_path_;
    std::string ode_path_;
    bool onnx_ready_ = false;
#if defined(SPATIOFUSE_HAS_ONNXRUNTIME)
    std::unique_ptr<Ort::Env> env_;
    std::unique_ptr<Ort::Session> ev_session_;
    std::unique_ptr<Ort::Session> ode_session_;
    std::unique_ptr<Ort::MemoryInfo> mem_info_;
#endif
};

} // namespace spatiofuse::ai
