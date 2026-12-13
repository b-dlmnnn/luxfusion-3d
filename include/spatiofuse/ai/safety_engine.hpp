#pragma once

#include <onnxruntime_cxx_api.h>
#include <array>
#include <string>
#include <vector>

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
    SafetyCriticalEngine(const std::string& evidential_onnx, const std::string& ode_onnx)
        : env_(ORT_LOGGING_LEVEL_WARNING, "SpatioFuseSafetyCore"),
          ev_session_(env_, evidential_onnx.c_str(), create_opts()),
          ode_session_(env_, ode_onnx.c_str(), create_opts()),
          mem_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {}

    std::array<float, 6> step_rk4(const std::array<float, 6>& state, float err_x, float err_y, float epis_unc, float dt) {
        const char* in_names[] = {"state_obs"};
        const char* out_names[] = {"state_derivative"};
        std::array<int64_t, 2> shape{1, 9};

        auto eval_f = [&](const std::array<float, 6>& s) -> std::array<float, 6> {
            std::vector<float> inp{s[0], s[1], s[2], s[3], s[4], s[5], err_x, err_y, epis_unc};
            Ort::Value t_in = Ort::Value::CreateTensor<float>(mem_info_, inp.data(), 9, shape.data(), 2);
            auto out = ode_session_.Run(Ort::RunOptions{nullptr}, in_names, &t_in, 1, out_names, 1);
            const float* d = out[0].GetTensorData<float>();
            return {d[0], d[1], d[2], d[3], d[4], d[5]};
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
    static Ort::SessionOptions create_opts() {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(8);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        return opts;
    }

    Ort::Env env_;
    Ort::Session ev_session_;
    Ort::Session ode_session_;
    Ort::MemoryInfo mem_info_;
};

} // namespace spatiofuse::ai
