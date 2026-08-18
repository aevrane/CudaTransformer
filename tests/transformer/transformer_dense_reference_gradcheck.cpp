#include "slm/transformer/DenseTransformerReference.h"

#include <iomanip>
#include <iostream>
#include <vector>

int main()
{
    using Mina::Slm::Transformer::DenseTransformerConfig;
    using Mina::Slm::Transformer::DenseTransformerGradcheckRow;
    using Mina::Slm::Transformer::DenseTransformerOverfitPoint;
    using Mina::Slm::Transformer::DenseTransformerParameterCount;
    using Mina::Slm::Transformer::DenseTransformerReference;

    const DenseTransformerConfig targetConfig = DenseTransformerReference::MakeTargetConfig();
    const DenseTransformerParameterCount targetParams =
        DenseTransformerReference::CountParameterGroups(targetConfig);

    const double epsilon = 1.0e-5;
    const double tolerance = 1.0e-5;
    DenseTransformerConfig tinyConfig = DenseTransformerReference::MakeTinyGradcheckConfig();
    DenseTransformerConfig twoLayerConfig = DenseTransformerReference::MakeTinyTwoLayerGradcheckConfig();
    auto model = DenseTransformerReference::MakeDeterministicModel(tinyConfig, 1337);
    auto twoLayerModel = DenseTransformerReference::MakeDeterministicModel(twoLayerConfig, 1337);
    const std::vector<int> tokens = {3, 5, 7, 11, 13, 2, 9, 4};

    const auto result = DenseTransformerReference::ForwardBackward(model, tokens);
    const auto rows = DenseTransformerReference::RunGradcheck(model, tokens, epsilon, tolerance);
    const auto twoLayerResult = DenseTransformerReference::ForwardBackward(twoLayerModel, tokens);
    const auto twoLayerRows = DenseTransformerReference::RunGradcheck(twoLayerModel, tokens, epsilon, tolerance);
    const auto componentRows = DenseTransformerReference::RunComponentGradchecks(epsilon, tolerance);
    const auto lossCurve = DenseTransformerReference::RunTinyOverfit(
        DenseTransformerReference::MakeDeterministicModel(tinyConfig, 2026),
        std::vector<int>{1, 2, 3, 1, 2, 3, 1, 2},
        40,
        0.1);

    bool pass = result.activeTokens > 0 &&
        targetConfig.vocabSize == 32000 &&
        targetConfig.contextLength == 2048 &&
        targetConfig.modelDim == 1024 &&
        targetConfig.layerCount == 32 &&
        targetConfig.ffDim == 4096 &&
        targetConfig.headCount == 16 &&
        targetParams.embedding == 32768000 &&
        targetParams.attentionMatrices == 134217728 &&
        targetParams.ffnMatrices == 268435456 &&
        targetParams.ffnBiases == 163840 &&
        targetParams.layerNormGains == 65536 &&
        targetParams.finalNormGain == 1024 &&
        targetParams.sparsifiable == 402653184 &&
        targetParams.nonSparsifiable == 32998400 &&
        targetParams.denseTotal == 435651584 &&
        targetParams.projectedNonzeroAtTwoOfFour == 234324992;
    std::cout << std::fixed << std::setprecision(10);
    std::cout << "transformer_phase2_stage_a_dense_reference:\n";
    std::cout << "  target_config="
              << "vocab:" << targetConfig.vocabSize
              << ",context:" << targetConfig.contextLength
              << ",d_model:" << targetConfig.modelDim
              << ",layers:" << targetConfig.layerCount
              << ",d_ff:" << targetConfig.ffDim
              << ",heads:" << targetConfig.headCount
              << ",tied_embeddings:true,rope:true,pre_norm_rmsnorm:true,exact_erf_gelu:true\n";
    std::cout << "  target_parameter_count:\n"
              << "    embedding=" << targetParams.embedding << "\n"
              << "    attention_matrices=" << targetParams.attentionMatrices << "\n"
              << "    ffn_matrices=" << targetParams.ffnMatrices << "\n"
              << "    ffn_biases=" << targetParams.ffnBiases << "\n"
              << "    layer_norm_gains=" << targetParams.layerNormGains << "\n"
              << "    final_norm_gain=" << targetParams.finalNormGain << "\n"
              << "    sparsifiable=" << targetParams.sparsifiable << "\n"
              << "    non_sparsifiable=" << targetParams.nonSparsifiable << "\n"
              << "    dense_total=" << targetParams.denseTotal << "\n"
              << "    projected_nonzero_at_2_of_4="
              << targetParams.projectedNonzeroAtTwoOfFour << "\n";
    std::cout << "  gradcheck_scope=tiny_configs_only_no_full_target_allocation\n";
    std::cout << "  tiny_config="
              << "vocab:" << tinyConfig.vocabSize
              << ",context:" << tinyConfig.contextLength
              << ",d_model:" << tinyConfig.modelDim
              << ",layers:" << tinyConfig.layerCount
              << ",d_ff:" << tinyConfig.ffDim
              << ",heads:" << tinyConfig.headCount << "\n";
    std::cout << "  loss=" << result.loss
              << " active_tokens=" << result.activeTokens << "\n";
    std::cout << "whole_model_gradcheck_1_layer:\n";
    for (const DenseTransformerGradcheckRow& row : rows)
    {
        pass = pass && row.pass;
        std::cout << "  " << row.component << "." << row.tensor
                  << " max_abs=" << row.maxAbsError
                  << " max_rel=" << row.maxRelError
                  << " max_finite=" << row.maxFinite
                  << " max_analytic=" << row.maxAnalytic
                  << " criterion=" << row.passCriterion
                  << " pass=" << (row.pass ? "true" : "false") << "\n";
    }

    std::cout << "whole_model_gradcheck_2_layer:\n";
    std::cout << "  loss=" << twoLayerResult.loss
              << " active_tokens=" << twoLayerResult.activeTokens
              << " layers=" << twoLayerConfig.layerCount << "\n";
    for (const DenseTransformerGradcheckRow& row : twoLayerRows)
    {
        pass = pass && row.pass;
        std::cout << "  " << row.component << "." << row.tensor
                  << " max_abs=" << row.maxAbsError
                  << " max_rel=" << row.maxRelError
                  << " max_finite=" << row.maxFinite
                  << " max_analytic=" << row.maxAnalytic
                  << " criterion=" << row.passCriterion
                  << " pass=" << (row.pass ? "true" : "false") << "\n";
        if ((row.tensor == "wq_l0" || row.tensor == "wq_l1" ||
             row.tensor == "wk_l0" || row.tensor == "wk_l1") &&
            row.passCriterion != "relative")
        {
            pass = false;
            std::cout << "  HARDENING_STOP: " << row.tensor
                      << " did not pass by relative criterion\n";
        }
    }

    std::cout << "component_gradcheck:\n";
    for (const DenseTransformerGradcheckRow& row : componentRows)
    {
        pass = pass && row.pass;
        std::cout << "  " << row.component << "." << row.tensor
                  << " max_abs=" << row.maxAbsError
                  << " max_rel=" << row.maxRelError
                  << " max_finite=" << row.maxFinite
                  << " max_analytic=" << row.maxAnalytic
                  << " criterion=" << row.passCriterion
                  << " pass=" << (row.pass ? "true" : "false") << "\n";
    }

    std::cout << "tiny_overfit_loss_curve:\n";
    for (const DenseTransformerOverfitPoint& point : lossCurve)
    {
        std::cout << "  step=" << point.step
                  << " loss=" << point.loss << "\n";
    }
    if (!lossCurve.empty())
    {
        pass = pass && lossCurve.back().loss < lossCurve.front().loss;
    }

    std::cout << "VERDICT: " << (pass ? "PASS" : "FAIL") << "\n";
    return pass ? 0 : 1;
}
