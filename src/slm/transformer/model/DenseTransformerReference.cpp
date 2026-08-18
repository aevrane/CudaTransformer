#include "slm/transformer/DenseTransformerReference.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>

namespace Mina::Slm::Transformer
{

namespace
{

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kRelativeSignalFloor = 1.0e-5;

struct TapeNode
{
    double value = 0.0;
    double grad = 0.0;
    std::vector<std::pair<int, double>> parents;
};

class Tape
{
public:
    struct Value
    {
        double value = 0.0;
        int id = -1;
    };

public:
    Value Constant(double value) const
    {
        return Value{value, -1};
    }

    Value Variable(double value)
    {
        TapeNode node;
        node.value = value;
        nodes.push_back(node);
        return Value{value, static_cast<int>(nodes.size() - 1)};
    }

    Value Unary(const Value& a, double value, double da)
    {
        TapeNode node;
        node.value = value;
        if (a.id >= 0)
        {
            node.parents.push_back({a.id, da});
        }
        nodes.push_back(node);
        return Value{value, static_cast<int>(nodes.size() - 1)};
    }

    Value Binary(const Value& a, const Value& b, double value, double da, double db)
    {
        TapeNode node;
        node.value = value;
        if (a.id >= 0)
        {
            node.parents.push_back({a.id, da});
        }
        if (b.id >= 0)
        {
            node.parents.push_back({b.id, db});
        }
        nodes.push_back(node);
        return Value{value, static_cast<int>(nodes.size() - 1)};
    }

    double GetGradient(const Value& value) const
    {
        return value.id >= 0 ? nodes[static_cast<size_t>(value.id)].grad : 0.0;
    }

    void Backward(const Value& loss)
    {
        if (loss.id < 0)
        {
            return;
        }
        nodes[static_cast<size_t>(loss.id)].grad = 1.0;
        for (int i = static_cast<int>(nodes.size()) - 1; i >= 0; --i)
        {
            const double upstream = nodes[static_cast<size_t>(i)].grad;
            for (const std::pair<int, double>& parent : nodes[static_cast<size_t>(i)].parents)
            {
                nodes[static_cast<size_t>(parent.first)].grad += upstream * parent.second;
            }
        }
    }

private:
    std::vector<TapeNode> nodes;
};

using AValue = Tape::Value;

AValue Add(Tape& tape, const AValue& a, const AValue& b)
{
    return tape.Binary(a, b, a.value + b.value, 1.0, 1.0);
}

AValue Sub(Tape& tape, const AValue& a, const AValue& b)
{
    return tape.Binary(a, b, a.value - b.value, 1.0, -1.0);
}

AValue Mul(Tape& tape, const AValue& a, const AValue& b)
{
    return tape.Binary(a, b, a.value * b.value, b.value, a.value);
}

AValue Div(Tape& tape, const AValue& a, const AValue& b)
{
    return tape.Binary(a, b, a.value / b.value, 1.0 / b.value, -a.value / (b.value * b.value));
}

AValue Exp(Tape& tape, const AValue& a)
{
    const double value = std::exp(a.value);
    return tape.Unary(a, value, value);
}

AValue Log(Tape& tape, const AValue& a)
{
    return tape.Unary(a, std::log(a.value), 1.0 / a.value);
}

AValue Erf(Tape& tape, const AValue& a)
{
    const double value = std::erf(a.value);
    const double derivative = 2.0 / std::sqrt(kPi) * std::exp(-(a.value * a.value));
    return tape.Unary(a, value, derivative);
}

AValue Sqrt(Tape& tape, const AValue& a)
{
    const double value = std::sqrt(a.value);
    return tape.Unary(a, value, 0.5 / value);
}

AValue AddConst(Tape& tape, const AValue& a, double b)
{
    return tape.Binary(a, tape.Constant(b), a.value + b, 1.0, 0.0);
}

AValue MulConst(Tape& tape, const AValue& a, double b)
{
    return tape.Binary(a, tape.Constant(b), a.value * b, b, 0.0);
}

AValue Gelu(Tape& tape, const AValue& x)
{
    const AValue cdf = MulConst(tape, AddConst(tape, Erf(tape, MulConst(tape, x, 1.0 / std::sqrt(2.0))), 1.0), 0.5);
    return Mul(tape, x, cdf);
}

std::vector<double> MakeValues(size_t count, uint32_t& state, double scale)
{
    std::vector<double> values(count, 0.0);
    for (double& value : values)
    {
        state = state * 1664525u + 1013904223u;
        const double unit = static_cast<double>((state >> 8) & 0x00ffffffu) / static_cast<double>(0x00ffffffu);
        value = (unit * 2.0 - 1.0) * scale;
    }
    return values;
}

void RequireValidConfig(const DenseTransformerConfig& config)
{
    if (config.vocabSize <= 1 || config.contextLength <= 0 || config.modelDim <= 0 ||
        config.layerCount <= 0 || config.ffDim <= 0 || config.headCount <= 0 ||
        config.modelDim % config.headCount != 0)
    {
        throw std::invalid_argument("invalid dense transformer config");
    }
}

std::vector<AValue> MakeParameters(Tape& tape, const std::vector<double>& values)
{
    std::vector<AValue> out;
    out.reserve(values.size());
    for (double value : values)
    {
        out.push_back(tape.Variable(value));
    }
    return out;
}

struct ActiveLayer
{
    std::vector<AValue> attentionNormGain;
    std::vector<AValue> wq;
    std::vector<AValue> wk;
    std::vector<AValue> wv;
    std::vector<AValue> wo;
    std::vector<AValue> ffnNormGain;
    std::vector<AValue> wUp;
    std::vector<AValue> bUp;
    std::vector<AValue> wDown;
    std::vector<AValue> bDown;
};

struct ActiveModel
{
    DenseTransformerConfig config;
    std::vector<AValue> tokenEmbedding;
    std::vector<AValue> finalNormGain;
    std::vector<ActiveLayer> layers;
};

ActiveModel MakeActiveModel(Tape& tape, const DenseTransformerModel& model)
{
    ActiveModel active;
    active.config = model.config;
    active.tokenEmbedding = MakeParameters(tape, model.tokenEmbedding);
    active.finalNormGain = MakeParameters(tape, model.finalNormGain);
    active.layers.resize(model.layers.size());
    for (size_t i = 0; i < model.layers.size(); ++i)
    {
        active.layers[i].attentionNormGain = MakeParameters(tape, model.layers[i].attentionNormGain);
        active.layers[i].wq = MakeParameters(tape, model.layers[i].wq);
        active.layers[i].wk = MakeParameters(tape, model.layers[i].wk);
        active.layers[i].wv = MakeParameters(tape, model.layers[i].wv);
        active.layers[i].wo = MakeParameters(tape, model.layers[i].wo);
        active.layers[i].ffnNormGain = MakeParameters(tape, model.layers[i].ffnNormGain);
        active.layers[i].wUp = MakeParameters(tape, model.layers[i].wUp);
        active.layers[i].bUp = MakeParameters(tape, model.layers[i].bUp);
        active.layers[i].wDown = MakeParameters(tape, model.layers[i].wDown);
        active.layers[i].bDown = MakeParameters(tape, model.layers[i].bDown);
    }
    return active;
}

std::vector<AValue> RmsNorm(
    Tape& tape,
    const std::vector<AValue>& x,
    const std::vector<AValue>& gain,
    double epsilon)
{
    AValue sumSquares = tape.Constant(0.0);
    for (const AValue& value : x)
    {
        sumSquares = Add(tape, sumSquares, Mul(tape, value, value));
    }
    const AValue meanSquares = MulConst(tape, sumSquares, 1.0 / static_cast<double>(x.size()));
    const AValue denom = Sqrt(tape, AddConst(tape, meanSquares, epsilon));
    std::vector<AValue> out(x.size());
    for (size_t i = 0; i < x.size(); ++i)
    {
        out[i] = Mul(tape, Div(tape, x[i], denom), gain[i]);
    }
    return out;
}

std::vector<AValue> MatVec(
    Tape& tape,
    const std::vector<AValue>& x,
    const std::vector<AValue>& weights,
    int outDim)
{
    const int inDim = static_cast<int>(x.size());
    std::vector<AValue> out(static_cast<size_t>(outDim), tape.Constant(0.0));
    for (int i = 0; i < inDim; ++i)
    {
        for (int o = 0; o < outDim; ++o)
        {
            const size_t index = static_cast<size_t>(i * outDim + o);
            out[static_cast<size_t>(o)] = Add(tape, out[static_cast<size_t>(o)], Mul(tape, x[static_cast<size_t>(i)], weights[index]));
        }
    }
    return out;
}

void ApplyRope(Tape& tape, std::vector<AValue>& x, int headCount, int position)
{
    const int headDim = static_cast<int>(x.size()) / headCount;
    for (int h = 0; h < headCount; ++h)
    {
        for (int i = 0; i + 1 < headDim; i += 2)
        {
            const double theta = std::pow(10000.0, -static_cast<double>(i) / static_cast<double>(headDim));
            const double angle = static_cast<double>(position) * theta;
            const double c = std::cos(angle);
            const double s = std::sin(angle);
            const int base = h * headDim + i;
            const AValue a = x[static_cast<size_t>(base)];
            const AValue b = x[static_cast<size_t>(base + 1)];
            x[static_cast<size_t>(base)] = Sub(tape, MulConst(tape, a, c), MulConst(tape, b, s));
            x[static_cast<size_t>(base + 1)] = Add(tape, MulConst(tape, a, s), MulConst(tape, b, c));
        }
    }
}

std::vector<std::vector<AValue>> ForwardStates(
    Tape& tape,
    const ActiveModel& model,
    const std::vector<int>& tokens)
{
    const DenseTransformerConfig& cfg = model.config;
    const int T = static_cast<int>(tokens.size());
    const int D = cfg.modelDim;
    const int H = cfg.headCount;
    const int Hd = D / H;

    std::vector<std::vector<AValue>> x(static_cast<size_t>(T), std::vector<AValue>(static_cast<size_t>(D), tape.Constant(0.0)));
    for (int t = 0; t < T; ++t)
    {
        const int token = tokens[static_cast<size_t>(t)];
        for (int d = 0; d < D; ++d)
        {
            x[static_cast<size_t>(t)][static_cast<size_t>(d)] =
                model.tokenEmbedding[static_cast<size_t>(token * D + d)];
        }
    }

    for (int layerIndex = 0; layerIndex < cfg.layerCount; ++layerIndex)
    {
        const ActiveLayer& layer = model.layers[static_cast<size_t>(layerIndex)];
        std::vector<std::vector<AValue>> norm(static_cast<size_t>(T));
        std::vector<std::vector<AValue>> q(static_cast<size_t>(T));
        std::vector<std::vector<AValue>> k(static_cast<size_t>(T));
        std::vector<std::vector<AValue>> v(static_cast<size_t>(T));
        for (int t = 0; t < T; ++t)
        {
            norm[static_cast<size_t>(t)] = RmsNorm(tape, x[static_cast<size_t>(t)], layer.attentionNormGain, cfg.rmsNormEpsilon);
            q[static_cast<size_t>(t)] = MatVec(tape, norm[static_cast<size_t>(t)], layer.wq, D);
            k[static_cast<size_t>(t)] = MatVec(tape, norm[static_cast<size_t>(t)], layer.wk, D);
            v[static_cast<size_t>(t)] = MatVec(tape, norm[static_cast<size_t>(t)], layer.wv, D);
            ApplyRope(tape, q[static_cast<size_t>(t)], H, t);
            ApplyRope(tape, k[static_cast<size_t>(t)], H, t);
        }

        std::vector<std::vector<AValue>> context(static_cast<size_t>(T), std::vector<AValue>(static_cast<size_t>(D), tape.Constant(0.0)));
        for (int t = 0; t < T; ++t)
        {
            for (int h = 0; h < H; ++h)
            {
                std::vector<AValue> scores(static_cast<size_t>(t + 1), tape.Constant(0.0));
                for (int s = 0; s <= t; ++s)
                {
                    AValue dot = tape.Constant(0.0);
                    for (int d = 0; d < Hd; ++d)
                    {
                        const int index = h * Hd + d;
                        dot = Add(tape, dot, Mul(tape, q[static_cast<size_t>(t)][static_cast<size_t>(index)], k[static_cast<size_t>(s)][static_cast<size_t>(index)]));
                    }
                    scores[static_cast<size_t>(s)] = MulConst(tape, dot, 1.0 / std::sqrt(static_cast<double>(Hd)));
                }
                double maxScore = scores[0].value;
                for (const AValue& score : scores)
                {
                    maxScore = std::max(maxScore, score.value);
                }
                AValue denom = tape.Constant(0.0);
                std::vector<AValue> exps(scores.size(), tape.Constant(0.0));
                for (size_t s = 0; s < scores.size(); ++s)
                {
                    exps[s] = Exp(tape, AddConst(tape, scores[s], -maxScore));
                    denom = Add(tape, denom, exps[s]);
                }
                for (int s = 0; s <= t; ++s)
                {
                    const AValue prob = Div(tape, exps[static_cast<size_t>(s)], denom);
                    for (int d = 0; d < Hd; ++d)
                    {
                        const int index = h * Hd + d;
                        context[static_cast<size_t>(t)][static_cast<size_t>(index)] =
                            Add(tape, context[static_cast<size_t>(t)][static_cast<size_t>(index)],
                                Mul(tape, prob, v[static_cast<size_t>(s)][static_cast<size_t>(index)]));
                    }
                }
            }
        }

        for (int t = 0; t < T; ++t)
        {
            const std::vector<AValue> delta = MatVec(tape, context[static_cast<size_t>(t)], layer.wo, D);
            for (int d = 0; d < D; ++d)
            {
                x[static_cast<size_t>(t)][static_cast<size_t>(d)] =
                    Add(tape, x[static_cast<size_t>(t)][static_cast<size_t>(d)], delta[static_cast<size_t>(d)]);
            }
        }

        for (int t = 0; t < T; ++t)
        {
            std::vector<AValue> ffnNorm = RmsNorm(tape, x[static_cast<size_t>(t)], layer.ffnNormGain, cfg.rmsNormEpsilon);
            std::vector<AValue> hidden = MatVec(tape, ffnNorm, layer.wUp, cfg.ffDim);
            for (int i = 0; i < cfg.ffDim; ++i)
            {
                hidden[static_cast<size_t>(i)] = Gelu(tape, Add(tape, hidden[static_cast<size_t>(i)], layer.bUp[static_cast<size_t>(i)]));
            }
            std::vector<AValue> delta = MatVec(tape, hidden, layer.wDown, D);
            for (int d = 0; d < D; ++d)
            {
                x[static_cast<size_t>(t)][static_cast<size_t>(d)] =
                    Add(tape, x[static_cast<size_t>(t)][static_cast<size_t>(d)],
                        Add(tape, delta[static_cast<size_t>(d)], layer.bDown[static_cast<size_t>(d)]));
            }
        }
    }

    return x;
}

AValue ForwardLossActive(Tape& tape, const ActiveModel& model, const std::vector<int>& tokens)
{
    if (tokens.size() < 2)
    {
        return tape.Constant(0.0);
    }

    const DenseTransformerConfig& cfg = model.config;
    std::vector<std::vector<AValue>> states = ForwardStates(tape, model, tokens);
    AValue total = tape.Constant(0.0);
    int active = 0;
    for (int t = 0; t < static_cast<int>(tokens.size()) - 1; ++t)
    {
        std::vector<AValue> norm = RmsNorm(tape, states[static_cast<size_t>(t)], model.finalNormGain, cfg.rmsNormEpsilon);
        std::vector<AValue> logits(static_cast<size_t>(cfg.vocabSize), tape.Constant(0.0));
        for (int v = 0; v < cfg.vocabSize; ++v)
        {
            for (int d = 0; d < cfg.modelDim; ++d)
            {
                logits[static_cast<size_t>(v)] = Add(tape, logits[static_cast<size_t>(v)],
                    Mul(tape, norm[static_cast<size_t>(d)], model.tokenEmbedding[static_cast<size_t>(v * cfg.modelDim + d)]));
            }
        }
        double maxLogit = logits[0].value;
        for (const AValue& logit : logits)
        {
            maxLogit = std::max(maxLogit, logit.value);
        }
        AValue denom = tape.Constant(0.0);
        for (const AValue& logit : logits)
        {
            denom = Add(tape, denom, Exp(tape, AddConst(tape, logit, -maxLogit)));
        }
        const int target = tokens[static_cast<size_t>(t + 1)];
        const AValue loss = Sub(tape, AddConst(tape, Log(tape, denom), maxLogit), logits[static_cast<size_t>(target)]);
        total = Add(tape, total, loss);
        ++active;
    }
    return MulConst(tape, total, 1.0 / static_cast<double>(active));
}

void ExtractGradients(
    const Tape& tape,
    const ActiveModel& active,
    DenseTransformerGradients& gradients)
{
    for (size_t i = 0; i < active.tokenEmbedding.size(); ++i)
    {
        gradients.tokenEmbedding[i] = tape.GetGradient(active.tokenEmbedding[i]);
    }
    for (size_t i = 0; i < active.finalNormGain.size(); ++i)
    {
        gradients.finalNormGain[i] = tape.GetGradient(active.finalNormGain[i]);
    }
    for (size_t layerIndex = 0; layerIndex < active.layers.size(); ++layerIndex)
    {
        const ActiveLayer& src = active.layers[layerIndex];
        DenseTransformerLayerValues& dst = gradients.layers[layerIndex];
        for (size_t i = 0; i < src.attentionNormGain.size(); ++i) dst.attentionNormGain[i] = tape.GetGradient(src.attentionNormGain[i]);
        for (size_t i = 0; i < src.wq.size(); ++i) dst.wq[i] = tape.GetGradient(src.wq[i]);
        for (size_t i = 0; i < src.wk.size(); ++i) dst.wk[i] = tape.GetGradient(src.wk[i]);
        for (size_t i = 0; i < src.wv.size(); ++i) dst.wv[i] = tape.GetGradient(src.wv[i]);
        for (size_t i = 0; i < src.wo.size(); ++i) dst.wo[i] = tape.GetGradient(src.wo[i]);
        for (size_t i = 0; i < src.ffnNormGain.size(); ++i) dst.ffnNormGain[i] = tape.GetGradient(src.ffnNormGain[i]);
        for (size_t i = 0; i < src.wUp.size(); ++i) dst.wUp[i] = tape.GetGradient(src.wUp[i]);
        for (size_t i = 0; i < src.bUp.size(); ++i) dst.bUp[i] = tape.GetGradient(src.bUp[i]);
        for (size_t i = 0; i < src.wDown.size(); ++i) dst.wDown[i] = tape.GetGradient(src.wDown[i]);
        for (size_t i = 0; i < src.bDown.size(); ++i) dst.bDown[i] = tape.GetGradient(src.bDown[i]);
    }
}

struct TensorCheck
{
    std::string component;
    std::string tensor;
    const std::vector<double>* values = nullptr;
    const std::vector<double>* gradients = nullptr;
    std::vector<double>* mutableValues = nullptr;
};

void AccumulateError(
    DenseTransformerGradcheckRow& row,
    double finite,
    double analytic)
{
    const double absError = std::abs(finite - analytic);
    const double denominator = std::abs(finite) + std::abs(analytic);
    row.maxAbsError = std::max(row.maxAbsError, absError);
    if (denominator >= kRelativeSignalFloor)
    {
        const double relError = absError / denominator;
        row.maxRelError = std::max(row.maxRelError, relError);
    }
    row.maxFinite = std::max(row.maxFinite, std::abs(finite));
    row.maxAnalytic = std::max(row.maxAnalytic, std::abs(analytic));
}

void FinalizeGradcheckRow(
    DenseTransformerGradcheckRow& row,
    double tolerance)
{
    const double absoluteFallback = tolerance * 0.1;
    const bool hasRelativeSignal = std::max(row.maxFinite, row.maxAnalytic) >= kRelativeSignalFloor;
    if (hasRelativeSignal && row.maxRelError <= tolerance && row.maxAbsError <= absoluteFallback)
    {
        row.pass = true;
        row.passCriterion = "relative";
        row.note = "meaningful-gradient entries pass relative tolerance; near-zero entries remain under absolute floor";
    }
    else if (row.maxAbsError <= absoluteFallback)
    {
        row.pass = true;
        row.passCriterion = "absolute_fallback";
        row.note = "max_abs <= tolerance*0.1; valid only for near-zero gradients";
    }
    else
    {
        row.pass = false;
        row.passCriterion = "fail";
        row.note = "neither relative nor small-absolute criterion passed";
    }
}

DenseTransformerGradcheckRow RunVectorGradcheck(
    const std::string& component,
    const std::string& tensor,
    const std::vector<double>& values,
    const std::function<double(const std::vector<double>&, std::vector<double>&)>& lossAndGrad,
    double epsilon,
    double tolerance)
{
    std::vector<double> analytic(values.size(), 0.0);
    (void)lossAndGrad(values, analytic);

    DenseTransformerGradcheckRow row;
    row.component = component;
    row.tensor = tensor;
    for (size_t i = 0; i < values.size(); ++i)
    {
        std::vector<double> plusValues = values;
        std::vector<double> minusValues = values;
        plusValues[i] += epsilon;
        minusValues[i] -= epsilon;
        std::vector<double> ignored;
        const double plus = lossAndGrad(plusValues, ignored);
        const double minus = lossAndGrad(minusValues, ignored);
        const double finite = (plus - minus) / (2.0 * epsilon);
        AccumulateError(row, finite, analytic[i]);
    }
    FinalizeGradcheckRow(row, tolerance);
    return row;
}

void AddLayerChecks(
    std::vector<TensorCheck>& checks,
    DenseTransformerModel& model,
    const DenseTransformerGradients& gradients)
{
    checks.push_back({"Embeddings", "token_embedding", &model.tokenEmbedding, &gradients.tokenEmbedding, &model.tokenEmbedding});
    checks.push_back({"RMSNorm", "final_norm_gain", &model.finalNormGain, &gradients.finalNormGain, &model.finalNormGain});
    for (size_t layer = 0; layer < model.layers.size(); ++layer)
    {
        DenseTransformerLayerValues& layerValues = model.layers[layer];
        const DenseTransformerLayerValues& layerGradients = gradients.layers[layer];
        const std::string suffix = "_l" + std::to_string(layer);
        checks.push_back({"RMSNorm", "attention_norm_gain" + suffix, &layerValues.attentionNormGain, &layerGradients.attentionNormGain, &layerValues.attentionNormGain});
        checks.push_back({"Attention", "wq" + suffix, &layerValues.wq, &layerGradients.wq, &layerValues.wq});
        checks.push_back({"Attention", "wk" + suffix, &layerValues.wk, &layerGradients.wk, &layerValues.wk});
        checks.push_back({"Attention", "wv" + suffix, &layerValues.wv, &layerGradients.wv, &layerValues.wv});
        checks.push_back({"Attention", "wo" + suffix, &layerValues.wo, &layerGradients.wo, &layerValues.wo});
        checks.push_back({"RMSNorm", "ffn_norm_gain" + suffix, &layerValues.ffnNormGain, &layerGradients.ffnNormGain, &layerValues.ffnNormGain});
        checks.push_back({"FFN", "w_up" + suffix, &layerValues.wUp, &layerGradients.wUp, &layerValues.wUp});
        checks.push_back({"FFN", "b_up" + suffix, &layerValues.bUp, &layerGradients.bUp, &layerValues.bUp});
        checks.push_back({"FFN", "w_down" + suffix, &layerValues.wDown, &layerGradients.wDown, &layerValues.wDown});
        checks.push_back({"FFN", "b_down" + suffix, &layerValues.bDown, &layerGradients.bDown, &layerValues.bDown});
    }
}

std::vector<AValue> ConstVector(Tape& tape, const std::vector<double>& values)
{
    std::vector<AValue> out;
    out.reserve(values.size());
    for (double value : values)
    {
        out.push_back(tape.Constant(value));
    }
    return out;
}

double WeightedSquareLoss(Tape& tape, const std::vector<AValue>& values)
{
    AValue loss = tape.Constant(0.0);
    for (size_t i = 0; i < values.size(); ++i)
    {
        const double scale = 0.25 + 0.05 * static_cast<double>(i + 1);
        loss = Add(tape, loss, MulConst(tape, Mul(tape, values[i], values[i]), scale));
    }
    return loss.value;
}

std::pair<AValue, std::vector<AValue>> WeightedSquareLossValue(Tape& tape, const std::vector<AValue>& values)
{
    AValue loss = tape.Constant(0.0);
    for (size_t i = 0; i < values.size(); ++i)
    {
        const double scale = 0.25 + 0.05 * static_cast<double>(i + 1);
        loss = Add(tape, loss, MulConst(tape, Mul(tape, values[i], values[i]), scale));
    }
    return {loss, values};
}

AValue DotLossValue(
    Tape& tape,
    const std::vector<AValue>& values,
    const std::vector<double>& outputGradient)
{
    if (values.size() != outputGradient.size())
    {
        throw std::invalid_argument("output gradient size mismatch");
    }

    AValue loss = tape.Constant(0.0);
    for (size_t i = 0; i < values.size(); ++i)
    {
        loss = Add(tape, loss, MulConst(tape, values[i], outputGradient[i]));
    }
    return loss;
}

std::vector<double> ValuesOf(const std::vector<AValue>& values)
{
    std::vector<double> out(values.size(), 0.0);
    for (size_t i = 0; i < values.size(); ++i)
    {
        out[i] = values[i].value;
    }
    return out;
}

std::vector<double> GradientsOf(const Tape& tape, const std::vector<AValue>& values)
{
    std::vector<double> out(values.size(), 0.0);
    for (size_t i = 0; i < values.size(); ++i)
    {
        out[i] = tape.GetGradient(values[i]);
    }
    return out;
}

std::vector<AValue> FfnForward(
    Tape& tape,
    const std::vector<AValue>& x,
    const std::vector<AValue>& wUp,
    const std::vector<AValue>& bUp,
    const std::vector<AValue>& wDown,
    const std::vector<AValue>& bDown,
    int ffDim)
{
    std::vector<AValue> hidden = MatVec(tape, x, wUp, ffDim);
    for (int i = 0; i < ffDim; ++i)
    {
        hidden[static_cast<size_t>(i)] = Gelu(tape, Add(tape, hidden[static_cast<size_t>(i)], bUp[static_cast<size_t>(i)]));
    }
    std::vector<AValue> out = MatVec(tape, hidden, wDown, static_cast<int>(x.size()));
    for (size_t i = 0; i < out.size(); ++i)
    {
        out[i] = Add(tape, out[i], bDown[i]);
    }
    return out;
}

std::vector<AValue> AttentionForward(
    Tape& tape,
    const std::vector<std::vector<AValue>>& x,
    const std::vector<AValue>& wq,
    const std::vector<AValue>& wk,
    const std::vector<AValue>& wv,
    const std::vector<AValue>& wo,
    int headCount)
{
    const int T = static_cast<int>(x.size());
    const int D = static_cast<int>(x[0].size());
    const int Hd = D / headCount;
    std::vector<std::vector<AValue>> q(static_cast<size_t>(T));
    std::vector<std::vector<AValue>> k(static_cast<size_t>(T));
    std::vector<std::vector<AValue>> v(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t)
    {
        q[static_cast<size_t>(t)] = MatVec(tape, x[static_cast<size_t>(t)], wq, D);
        k[static_cast<size_t>(t)] = MatVec(tape, x[static_cast<size_t>(t)], wk, D);
        v[static_cast<size_t>(t)] = MatVec(tape, x[static_cast<size_t>(t)], wv, D);
        ApplyRope(tape, q[static_cast<size_t>(t)], headCount, t);
        ApplyRope(tape, k[static_cast<size_t>(t)], headCount, t);
    }

    std::vector<std::vector<AValue>> context(static_cast<size_t>(T), std::vector<AValue>(static_cast<size_t>(D), tape.Constant(0.0)));
    for (int t = 0; t < T; ++t)
    {
        for (int h = 0; h < headCount; ++h)
        {
            std::vector<AValue> scores(static_cast<size_t>(t + 1), tape.Constant(0.0));
            for (int s = 0; s <= t; ++s)
            {
                AValue dot = tape.Constant(0.0);
                for (int d = 0; d < Hd; ++d)
                {
                    const int index = h * Hd + d;
                    dot = Add(tape, dot, Mul(tape, q[static_cast<size_t>(t)][static_cast<size_t>(index)], k[static_cast<size_t>(s)][static_cast<size_t>(index)]));
                }
                scores[static_cast<size_t>(s)] = MulConst(tape, dot, 1.0 / std::sqrt(static_cast<double>(Hd)));
            }
            double maxScore = scores[0].value;
            for (const AValue& score : scores) maxScore = std::max(maxScore, score.value);
            AValue denom = tape.Constant(0.0);
            std::vector<AValue> exps(scores.size(), tape.Constant(0.0));
            for (size_t s = 0; s < scores.size(); ++s)
            {
                exps[s] = Exp(tape, AddConst(tape, scores[s], -maxScore));
                denom = Add(tape, denom, exps[s]);
            }
            for (int s = 0; s <= t; ++s)
            {
                const AValue prob = Div(tape, exps[static_cast<size_t>(s)], denom);
                for (int d = 0; d < Hd; ++d)
                {
                    const int index = h * Hd + d;
                    context[static_cast<size_t>(t)][static_cast<size_t>(index)] =
                        Add(tape, context[static_cast<size_t>(t)][static_cast<size_t>(index)],
                            Mul(tape, prob, v[static_cast<size_t>(s)][static_cast<size_t>(index)]));
                }
            }
        }
    }

    std::vector<AValue> flatOut;
    for (int t = 0; t < T; ++t)
    {
        std::vector<AValue> out = MatVec(tape, context[static_cast<size_t>(t)], wo, D);
        flatOut.insert(flatOut.end(), out.begin(), out.end());
    }
    return flatOut;
}

double CrossEntropyFromLogits(
    Tape& tape,
    const std::vector<AValue>& logits,
    int target,
    AValue* lossOut = nullptr)
{
    double maxLogit = logits[0].value;
    for (const AValue& logit : logits) maxLogit = std::max(maxLogit, logit.value);
    AValue denom = tape.Constant(0.0);
    for (const AValue& logit : logits)
    {
        denom = Add(tape, denom, Exp(tape, AddConst(tape, logit, -maxLogit)));
    }
    AValue loss = Sub(tape, AddConst(tape, Log(tape, denom), maxLogit), logits[static_cast<size_t>(target)]);
    if (lossOut != nullptr)
    {
        *lossOut = loss;
    }
    return loss.value;
}

} // namespace

DenseTransformerConfig DenseTransformerReference::MakeTargetConfig()
{
    return DenseTransformerConfig{};
}

DenseTransformerConfig DenseTransformerReference::MakeTinyGradcheckConfig()
{
    DenseTransformerConfig config;
    config.vocabSize = 17;
    config.contextLength = 8;
    config.modelDim = 8;
    config.layerCount = 1;
    config.ffDim = 16;
    config.headCount = 2;
    config.rmsNormEpsilon = 1.0e-5;
    return config;
}

DenseTransformerConfig DenseTransformerReference::MakeTinyTwoLayerGradcheckConfig()
{
    DenseTransformerConfig config = MakeTinyGradcheckConfig();
    config.layerCount = 2;
    return config;
}

DenseTransformerModel DenseTransformerReference::MakeDeterministicModel(
    const DenseTransformerConfig& config,
    uint32_t seed)
{
    RequireValidConfig(config);
    DenseTransformerModel model;
    model.config = config;
    uint32_t state = seed;
    const double scale = 0.03;
    model.tokenEmbedding = MakeValues(static_cast<size_t>(config.vocabSize) * config.modelDim, state, scale);
    model.finalNormGain.assign(static_cast<size_t>(config.modelDim), 1.0);
    model.layers.resize(static_cast<size_t>(config.layerCount));
    for (DenseTransformerLayerValues& layer : model.layers)
    {
        layer.attentionNormGain.assign(static_cast<size_t>(config.modelDim), 1.0);
        layer.wq = MakeValues(static_cast<size_t>(config.modelDim) * config.modelDim, state, scale);
        layer.wk = MakeValues(static_cast<size_t>(config.modelDim) * config.modelDim, state, scale);
        layer.wv = MakeValues(static_cast<size_t>(config.modelDim) * config.modelDim, state, scale);
        layer.wo = MakeValues(static_cast<size_t>(config.modelDim) * config.modelDim, state, scale);
        layer.ffnNormGain.assign(static_cast<size_t>(config.modelDim), 1.0);
        layer.wUp = MakeValues(static_cast<size_t>(config.modelDim) * config.ffDim, state, scale);
        layer.bUp.assign(static_cast<size_t>(config.ffDim), 0.0);
        layer.wDown = MakeValues(static_cast<size_t>(config.ffDim) * config.modelDim, state, scale);
        layer.bDown.assign(static_cast<size_t>(config.modelDim), 0.0);
    }
    return model;
}

DenseTransformerGradients DenseTransformerReference::MakeZeroGradients(
    const DenseTransformerConfig& config)
{
    DenseTransformerGradients gradients;
    gradients.tokenEmbedding.assign(static_cast<size_t>(config.vocabSize) * config.modelDim, 0.0);
    gradients.finalNormGain.assign(static_cast<size_t>(config.modelDim), 0.0);
    gradients.layers.resize(static_cast<size_t>(config.layerCount));
    for (DenseTransformerLayerValues& layer : gradients.layers)
    {
        layer.attentionNormGain.assign(static_cast<size_t>(config.modelDim), 0.0);
        layer.wq.assign(static_cast<size_t>(config.modelDim) * config.modelDim, 0.0);
        layer.wk.assign(static_cast<size_t>(config.modelDim) * config.modelDim, 0.0);
        layer.wv.assign(static_cast<size_t>(config.modelDim) * config.modelDim, 0.0);
        layer.wo.assign(static_cast<size_t>(config.modelDim) * config.modelDim, 0.0);
        layer.ffnNormGain.assign(static_cast<size_t>(config.modelDim), 0.0);
        layer.wUp.assign(static_cast<size_t>(config.modelDim) * config.ffDim, 0.0);
        layer.bUp.assign(static_cast<size_t>(config.ffDim), 0.0);
        layer.wDown.assign(static_cast<size_t>(config.ffDim) * config.modelDim, 0.0);
        layer.bDown.assign(static_cast<size_t>(config.modelDim), 0.0);
    }
    return gradients;
}

DenseTransformerParameterCount DenseTransformerReference::CountParameterGroups(
    const DenseTransformerConfig& config)
{
    RequireValidConfig(config);
    const int64_t D = config.modelDim;
    const int64_t F = config.ffDim;
    const int64_t V = config.vocabSize;
    const int64_t L = config.layerCount;

    DenseTransformerParameterCount count;
    count.embedding = V * D;
    count.attentionMatrices = L * 4 * D * D;
    count.ffnMatrices = L * 2 * D * F;
    count.ffnBiases = L * (F + D);
    count.layerNormGains = L * 2 * D;
    count.finalNormGain = D;
    count.sparsifiable = count.attentionMatrices + count.ffnMatrices;
    count.nonSparsifiable = count.embedding + count.ffnBiases +
        count.layerNormGains + count.finalNormGain;
    count.denseTotal = count.sparsifiable + count.nonSparsifiable;
    count.projectedNonzeroAtTwoOfFour = count.sparsifiable / 2 + count.nonSparsifiable;
    return count;
}

int64_t DenseTransformerReference::CountParameters(const DenseTransformerConfig& config)
{
    return CountParameterGroups(config).denseTotal;
}

DenseTransformerResult DenseTransformerReference::ForwardBackward(
    const DenseTransformerModel& model,
    const std::vector<int>& tokens)
{
    RequireValidConfig(model.config);
    Tape tape;
    const ActiveModel active = MakeActiveModel(tape, model);
    const AValue loss = ForwardLossActive(tape, active, tokens);
    tape.Backward(loss);

    DenseTransformerResult result;
    result.loss = loss.value;
    result.activeTokens = static_cast<int>(tokens.size()) - 1;
    result.gradients = MakeZeroGradients(model.config);
    ExtractGradients(tape, active, result.gradients);
    return result;
}

double DenseTransformerReference::ForwardLoss(
    const DenseTransformerModel& model,
    const std::vector<int>& tokens)
{
    RequireValidConfig(model.config);
    Tape tape;
    const ActiveModel active = MakeActiveModel(tape, model);
    return ForwardLossActive(tape, active, tokens).value;
}

std::vector<DenseTransformerGradcheckRow> DenseTransformerReference::RunGradcheck(
    const DenseTransformerModel& model,
    const std::vector<int>& tokens,
    double epsilon,
    double tolerance)
{
    DenseTransformerModel mutableModel = model;
    const DenseTransformerResult analytic = ForwardBackward(model, tokens);
    std::vector<TensorCheck> checks;
    AddLayerChecks(checks, mutableModel, analytic.gradients);

    std::vector<DenseTransformerGradcheckRow> rows;
    for (TensorCheck& check : checks)
    {
        DenseTransformerGradcheckRow row;
        row.component = check.component;
        row.tensor = check.tensor;
        for (size_t i = 0; i < check.mutableValues->size(); ++i)
        {
            const double original = (*check.mutableValues)[i];
            (*check.mutableValues)[i] = original + epsilon;
            const double plus = ForwardLoss(mutableModel, tokens);
            (*check.mutableValues)[i] = original - epsilon;
            const double minus = ForwardLoss(mutableModel, tokens);
            (*check.mutableValues)[i] = original;

            const double finite = (plus - minus) / (2.0 * epsilon);
            const double exact = (*check.gradients)[i];
            AccumulateError(row, finite, exact);
        }
        FinalizeGradcheckRow(row, tolerance);
        rows.push_back(row);
    }
    return rows;
}

std::vector<DenseTransformerGradcheckRow> DenseTransformerReference::RunComponentGradchecks(
    double epsilon,
    double tolerance)
{
    std::vector<DenseTransformerGradcheckRow> rows;

    const std::vector<double> rmsX = {0.25, -0.4, 0.7, -0.2};
    const std::vector<double> rmsGain = {1.0, 0.9, 1.1, 0.8};
    rows.push_back(RunVectorGradcheck(
        "RMSNorm",
        "input",
        rmsX,
        [rmsGain](const std::vector<double>& values, std::vector<double>& gradients) {
            Tape tape;
            const std::vector<AValue> x = MakeParameters(tape, values);
            const std::vector<AValue> gain = ConstVector(tape, rmsGain);
            const std::vector<AValue> y = RmsNorm(tape, x, gain, 1.0e-5);
            const auto lossPair = WeightedSquareLossValue(tape, y);
            tape.Backward(lossPair.first);
            gradients.assign(values.size(), 0.0);
            for (size_t i = 0; i < values.size(); ++i) gradients[i] = tape.GetGradient(x[i]);
            return lossPair.first.value;
        },
        epsilon,
        tolerance));
    rows.push_back(RunVectorGradcheck(
        "RMSNorm",
        "gain",
        rmsGain,
        [rmsX](const std::vector<double>& values, std::vector<double>& gradients) {
            Tape tape;
            const std::vector<AValue> x = ConstVector(tape, rmsX);
            const std::vector<AValue> gain = MakeParameters(tape, values);
            const std::vector<AValue> y = RmsNorm(tape, x, gain, 1.0e-5);
            const auto lossPair = WeightedSquareLossValue(tape, y);
            tape.Backward(lossPair.first);
            gradients.assign(values.size(), 0.0);
            for (size_t i = 0; i < values.size(); ++i) gradients[i] = tape.GetGradient(gain[i]);
            return lossPair.first.value;
        },
        epsilon,
        tolerance));

    const std::vector<double> ropeX = {0.2, -0.3, 0.5, 0.7, -0.4, 0.1, 0.6, -0.2};
    rows.push_back(RunVectorGradcheck(
        "RoPE",
        "input",
        ropeX,
        [](const std::vector<double>& values, std::vector<double>& gradients) {
            Tape tape;
            std::vector<AValue> x = MakeParameters(tape, values);
            const std::vector<AValue> originalX = x;
            ApplyRope(tape, x, 2, 3);
            const auto lossPair = WeightedSquareLossValue(tape, x);
            tape.Backward(lossPair.first);
            gradients.assign(values.size(), 0.0);
            for (size_t i = 0; i < values.size(); ++i) gradients[i] = tape.GetGradient(originalX[i]);
            return lossPair.first.value;
        },
        epsilon,
        tolerance));

    const int d = 4;
    const int ff = 6;
    std::vector<double> ffnX = {0.1, -0.2, 0.3, -0.4};
    std::vector<double> ffnWUp(static_cast<size_t>(d * ff), 0.0);
    std::vector<double> ffnBUp(static_cast<size_t>(ff), 0.0);
    std::vector<double> ffnWDown(static_cast<size_t>(ff * d), 0.0);
    std::vector<double> ffnBDown(static_cast<size_t>(d), 0.0);
    for (size_t i = 0; i < ffnWUp.size(); ++i) ffnWUp[i] = 0.01 * static_cast<double>(static_cast<int>(i % 7) - 3);
    for (size_t i = 0; i < ffnWDown.size(); ++i) ffnWDown[i] = 0.015 * static_cast<double>(static_cast<int>(i % 5) - 2);
    for (size_t i = 0; i < ffnBUp.size(); ++i) ffnBUp[i] = 0.02 * static_cast<double>(i + 1);
    for (size_t i = 0; i < ffnBDown.size(); ++i) ffnBDown[i] = -0.01 * static_cast<double>(i + 1);

    auto ffnLoss = [ffnX, ffnWUp, ffnBUp, ffnWDown, ffnBDown, d, ff](
        const std::string& tensor,
        const std::vector<double>& values,
        std::vector<double>& gradients) {
        Tape tape;
        std::vector<AValue> x = tensor == "input" ? MakeParameters(tape, values) : ConstVector(tape, ffnX);
        std::vector<AValue> wUp = tensor == "w_up" ? MakeParameters(tape, values) : ConstVector(tape, ffnWUp);
        std::vector<AValue> bUp = tensor == "b_up" ? MakeParameters(tape, values) : ConstVector(tape, ffnBUp);
        std::vector<AValue> wDown = tensor == "w_down" ? MakeParameters(tape, values) : ConstVector(tape, ffnWDown);
        std::vector<AValue> bDown = tensor == "b_down" ? MakeParameters(tape, values) : ConstVector(tape, ffnBDown);
        const std::vector<AValue> y = FfnForward(tape, x, wUp, bUp, wDown, bDown, ff);
        const auto lossPair = WeightedSquareLossValue(tape, y);
        tape.Backward(lossPair.first);
        const std::vector<AValue>* active = &x;
        if (tensor == "w_up") active = &wUp;
        if (tensor == "b_up") active = &bUp;
        if (tensor == "w_down") active = &wDown;
        if (tensor == "b_down") active = &bDown;
        gradients.assign(values.size(), 0.0);
        for (size_t i = 0; i < values.size(); ++i) gradients[i] = tape.GetGradient((*active)[i]);
        (void)d;
        return lossPair.first.value;
    };
    rows.push_back(RunVectorGradcheck("FFN", "input", ffnX, [ffnLoss](const std::vector<double>& v, std::vector<double>& g) { return ffnLoss("input", v, g); }, epsilon, tolerance));
    rows.push_back(RunVectorGradcheck("FFN", "w_up", ffnWUp, [ffnLoss](const std::vector<double>& v, std::vector<double>& g) { return ffnLoss("w_up", v, g); }, epsilon, tolerance));
    rows.push_back(RunVectorGradcheck("FFN", "b_up", ffnBUp, [ffnLoss](const std::vector<double>& v, std::vector<double>& g) { return ffnLoss("b_up", v, g); }, epsilon, tolerance));
    rows.push_back(RunVectorGradcheck("FFN", "w_down", ffnWDown, [ffnLoss](const std::vector<double>& v, std::vector<double>& g) { return ffnLoss("w_down", v, g); }, epsilon, tolerance));
    rows.push_back(RunVectorGradcheck("FFN", "b_down", ffnBDown, [ffnLoss](const std::vector<double>& v, std::vector<double>& g) { return ffnLoss("b_down", v, g); }, epsilon, tolerance));

    const int attT = 4;
    const int attD = 4;
    const int attHeads = 2;
    std::vector<double> attInput(static_cast<size_t>(attT * attD), 0.0);
    std::vector<double> attWq(static_cast<size_t>(attD * attD), 0.0);
    std::vector<double> attWk(static_cast<size_t>(attD * attD), 0.0);
    std::vector<double> attWv(static_cast<size_t>(attD * attD), 0.0);
    std::vector<double> attWo(static_cast<size_t>(attD * attD), 0.0);
    for (size_t i = 0; i < attInput.size(); ++i) attInput[i] = 0.40 * static_cast<double>(static_cast<int>(i % 9) - 4);
    for (size_t i = 0; i < attWq.size(); ++i) attWq[i] = 0.30 * static_cast<double>(static_cast<int>(i % 7) - 3);
    for (size_t i = 0; i < attWk.size(); ++i) attWk[i] = 0.20 * static_cast<double>(static_cast<int>(i % 5) - 2);
    for (size_t i = 0; i < attWv.size(); ++i) attWv[i] = 0.25 * static_cast<double>(static_cast<int>(i % 6) - 2);
    for (size_t i = 0; i < attWo.size(); ++i) attWo[i] = 0.15 * static_cast<double>(static_cast<int>(i % 8) - 3);
    auto attLoss = [attInput, attWq, attWk, attWv, attWo, attT, attD, attHeads](
        const std::string& tensor,
        const std::vector<double>& values,
        std::vector<double>& gradients) {
        Tape tape;
        std::vector<AValue> flatX = tensor == "input" ? MakeParameters(tape, values) : ConstVector(tape, attInput);
        std::vector<std::vector<AValue>> x(static_cast<size_t>(attT), std::vector<AValue>(static_cast<size_t>(attD), tape.Constant(0.0)));
        for (int t = 0; t < attT; ++t)
            for (int i = 0; i < attD; ++i)
                x[static_cast<size_t>(t)][static_cast<size_t>(i)] = flatX[static_cast<size_t>(t * attD + i)];
        std::vector<AValue> wq = tensor == "wq" ? MakeParameters(tape, values) : ConstVector(tape, attWq);
        std::vector<AValue> wk = tensor == "wk" ? MakeParameters(tape, values) : ConstVector(tape, attWk);
        std::vector<AValue> wv = tensor == "wv" ? MakeParameters(tape, values) : ConstVector(tape, attWv);
        std::vector<AValue> wo = tensor == "wo" ? MakeParameters(tape, values) : ConstVector(tape, attWo);
        const std::vector<AValue> y = AttentionForward(tape, x, wq, wk, wv, wo, attHeads);
        const auto lossPair = WeightedSquareLossValue(tape, y);
        tape.Backward(lossPair.first);
        const std::vector<AValue>* active = &flatX;
        if (tensor == "wq") active = &wq;
        if (tensor == "wk") active = &wk;
        if (tensor == "wv") active = &wv;
        if (tensor == "wo") active = &wo;
        gradients.assign(values.size(), 0.0);
        for (size_t i = 0; i < values.size(); ++i) gradients[i] = tape.GetGradient((*active)[i]);
        return lossPair.first.value;
    };
    rows.push_back(RunVectorGradcheck("Attention", "input", attInput, [attLoss](const std::vector<double>& v, std::vector<double>& g) { return attLoss("input", v, g); }, epsilon, tolerance));
    rows.push_back(RunVectorGradcheck("Attention", "wq", attWq, [attLoss](const std::vector<double>& v, std::vector<double>& g) { return attLoss("wq", v, g); }, epsilon, tolerance));
    rows.push_back(RunVectorGradcheck("Attention", "wk", attWk, [attLoss](const std::vector<double>& v, std::vector<double>& g) { return attLoss("wk", v, g); }, epsilon, tolerance));
    rows.push_back(RunVectorGradcheck("Attention", "wv", attWv, [attLoss](const std::vector<double>& v, std::vector<double>& g) { return attLoss("wv", v, g); }, epsilon, tolerance));
    rows.push_back(RunVectorGradcheck("Attention", "wo", attWo, [attLoss](const std::vector<double>& v, std::vector<double>& g) { return attLoss("wo", v, g); }, epsilon, tolerance));

    const std::vector<double> logits = {0.2, -0.1, 0.5, -0.3, 0.0};
    rows.push_back(RunVectorGradcheck(
        "CrossEntropy",
        "logits",
        logits,
        [](const std::vector<double>& values, std::vector<double>& gradients) {
            Tape tape;
            const std::vector<AValue> activeLogits = MakeParameters(tape, values);
            AValue loss;
            (void)CrossEntropyFromLogits(tape, activeLogits, 2, &loss);
            tape.Backward(loss);
            gradients.assign(values.size(), 0.0);
            for (size_t i = 0; i < values.size(); ++i) gradients[i] = tape.GetGradient(activeLogits[i]);
            return loss.value;
        },
        epsilon,
        tolerance));

    std::vector<double> emb(static_cast<size_t>(5 * 4), 0.0);
    for (size_t i = 0; i < emb.size(); ++i) emb[i] = 0.02 * static_cast<double>(static_cast<int>(i % 11) - 5);
    rows.push_back(RunVectorGradcheck(
        "EmbeddingTiedOutput",
        "embedding",
        emb,
        [](const std::vector<double>& values, std::vector<double>& gradients) {
            Tape tape;
            const int vocab = 5;
            const int dim = 4;
            const int inputToken = 1;
            const int targetToken = 3;
            const std::vector<AValue> embedding = MakeParameters(tape, values);
            std::vector<AValue> hidden(static_cast<size_t>(dim));
            for (int dIndex = 0; dIndex < dim; ++dIndex)
            {
                hidden[static_cast<size_t>(dIndex)] = embedding[static_cast<size_t>(inputToken * dim + dIndex)];
            }
            std::vector<AValue> logits(static_cast<size_t>(vocab), tape.Constant(0.0));
            for (int vIndex = 0; vIndex < vocab; ++vIndex)
            {
                for (int dIndex = 0; dIndex < dim; ++dIndex)
                {
                    logits[static_cast<size_t>(vIndex)] = Add(tape, logits[static_cast<size_t>(vIndex)],
                        Mul(tape, hidden[static_cast<size_t>(dIndex)], embedding[static_cast<size_t>(vIndex * dim + dIndex)]));
                }
            }
            AValue loss;
            (void)CrossEntropyFromLogits(tape, logits, targetToken, &loss);
            tape.Backward(loss);
            gradients.assign(values.size(), 0.0);
            for (size_t i = 0; i < values.size(); ++i) gradients[i] = tape.GetGradient(embedding[i]);
            return loss.value;
        },
        epsilon,
        tolerance));

    return rows;
}

DenseTransformerRmsNormResult DenseTransformerReference::RunRmsNormOracle(
    const std::vector<double>& input,
    const std::vector<double>& gain,
    const std::vector<double>& outputGradient,
    double epsilon)
{
    if (input.size() != gain.size())
    {
        throw std::invalid_argument("RMSNorm input/gain size mismatch");
    }

    Tape tape;
    const std::vector<AValue> activeInput = MakeParameters(tape, input);
    const std::vector<AValue> activeGain = MakeParameters(tape, gain);
    const std::vector<AValue> output = RmsNorm(tape, activeInput, activeGain, epsilon);
    const AValue loss = DotLossValue(tape, output, outputGradient);
    tape.Backward(loss);

    DenseTransformerRmsNormResult result;
    result.output = ValuesOf(output);
    result.inputGradient = GradientsOf(tape, activeInput);
    result.gainGradient = GradientsOf(tape, activeGain);
    return result;
}

DenseTransformerRopeResult DenseTransformerReference::RunRopeOracle(
    const std::vector<double>& input,
    int headCount,
    int position,
    const std::vector<double>& outputGradient)
{
    if (headCount <= 0 || input.empty() || static_cast<int>(input.size()) % headCount != 0)
    {
        throw std::invalid_argument("RoPE invalid head layout");
    }

    Tape tape;
    std::vector<AValue> activeInput = MakeParameters(tape, input);
    const std::vector<AValue> originalInput = activeInput;
    ApplyRope(tape, activeInput, headCount, position);
    const AValue loss = DotLossValue(tape, activeInput, outputGradient);
    tape.Backward(loss);

    DenseTransformerRopeResult result;
    result.output = ValuesOf(activeInput);
    result.inputGradient = GradientsOf(tape, originalInput);
    return result;
}

DenseTransformerAttentionResult DenseTransformerReference::RunAttentionOracle(
    const std::vector<double>& input,
    const std::vector<double>& wq,
    const std::vector<double>& wk,
    const std::vector<double>& wv,
    const std::vector<double>& wo,
    int sequenceLength,
    int modelDim,
    int headCount,
    const std::vector<double>& outputGradient)
{
    if (sequenceLength <= 0 || modelDim <= 0 || headCount <= 0 ||
        modelDim % headCount != 0 ||
        input.size() != static_cast<size_t>(sequenceLength * modelDim) ||
        wq.size() != static_cast<size_t>(modelDim * modelDim) ||
        wk.size() != static_cast<size_t>(modelDim * modelDim) ||
        wv.size() != static_cast<size_t>(modelDim * modelDim) ||
        wo.size() != static_cast<size_t>(modelDim * modelDim))
    {
        throw std::invalid_argument("attention oracle dimension mismatch");
    }

    Tape tape;
    const std::vector<AValue> flatInput = MakeParameters(tape, input);
    std::vector<std::vector<AValue>> x(
        static_cast<size_t>(sequenceLength),
        std::vector<AValue>(static_cast<size_t>(modelDim), tape.Constant(0.0)));
    for (int t = 0; t < sequenceLength; ++t)
    {
        for (int d = 0; d < modelDim; ++d)
        {
            x[static_cast<size_t>(t)][static_cast<size_t>(d)] =
                flatInput[static_cast<size_t>(t * modelDim + d)];
        }
    }

    const std::vector<AValue> activeWq = MakeParameters(tape, wq);
    const std::vector<AValue> activeWk = MakeParameters(tape, wk);
    const std::vector<AValue> activeWv = MakeParameters(tape, wv);
    const std::vector<AValue> activeWo = MakeParameters(tape, wo);
    const std::vector<AValue> output = AttentionForward(tape, x, activeWq, activeWk, activeWv, activeWo, headCount);
    const AValue loss = DotLossValue(tape, output, outputGradient);
    tape.Backward(loss);

    DenseTransformerAttentionResult result;
    result.output = ValuesOf(output);
    result.inputGradient = GradientsOf(tape, flatInput);
    result.wqGradient = GradientsOf(tape, activeWq);
    result.wkGradient = GradientsOf(tape, activeWk);
    result.wvGradient = GradientsOf(tape, activeWv);
    result.woGradient = GradientsOf(tape, activeWo);
    return result;
}

DenseTransformerFfnResult DenseTransformerReference::RunFfnOracle(
    const std::vector<double>& input,
    const std::vector<double>& wUp,
    const std::vector<double>& bUp,
    const std::vector<double>& wDown,
    const std::vector<double>& bDown,
    int modelDim,
    int ffDim,
    const std::vector<double>& outputGradient)
{
    if (modelDim <= 0 || ffDim <= 0 ||
        input.size() != static_cast<size_t>(modelDim) ||
        wUp.size() != static_cast<size_t>(modelDim * ffDim) ||
        bUp.size() != static_cast<size_t>(ffDim) ||
        wDown.size() != static_cast<size_t>(ffDim * modelDim) ||
        bDown.size() != static_cast<size_t>(modelDim))
    {
        throw std::invalid_argument("FFN oracle dimension mismatch");
    }

    Tape tape;
    const std::vector<AValue> activeInput = MakeParameters(tape, input);
    const std::vector<AValue> activeWUp = MakeParameters(tape, wUp);
    const std::vector<AValue> activeBUp = MakeParameters(tape, bUp);
    const std::vector<AValue> activeWDown = MakeParameters(tape, wDown);
    const std::vector<AValue> activeBDown = MakeParameters(tape, bDown);
    const std::vector<AValue> output = FfnForward(
        tape,
        activeInput,
        activeWUp,
        activeBUp,
        activeWDown,
        activeBDown,
        ffDim);
    const AValue loss = DotLossValue(tape, output, outputGradient);
    tape.Backward(loss);

    DenseTransformerFfnResult result;
    result.output = ValuesOf(output);
    result.inputGradient = GradientsOf(tape, activeInput);
    result.wUpGradient = GradientsOf(tape, activeWUp);
    result.bUpGradient = GradientsOf(tape, activeBUp);
    result.wDownGradient = GradientsOf(tape, activeWDown);
    result.bDownGradient = GradientsOf(tape, activeBDown);
    return result;
}

DenseTransformerCrossEntropyResult DenseTransformerReference::RunCrossEntropyOracle(
    const std::vector<double>& logits,
    int targetToken)
{
    if (targetToken < 0 || targetToken >= static_cast<int>(logits.size()))
    {
        throw std::invalid_argument("cross entropy target out of range");
    }

    Tape tape;
    const std::vector<AValue> activeLogits = MakeParameters(tape, logits);
    AValue loss;
    (void)CrossEntropyFromLogits(tape, activeLogits, targetToken, &loss);
    tape.Backward(loss);

    DenseTransformerCrossEntropyResult result;
    result.loss = loss.value;
    result.logitsGradient = GradientsOf(tape, activeLogits);
    return result;
}

DenseTransformerEmbeddingTiedOutputResult DenseTransformerReference::RunEmbeddingTiedOutputOracle(
    const std::vector<double>& embedding,
    int vocabSize,
    int modelDim,
    int inputToken,
    int targetToken)
{
    if (vocabSize <= 0 || modelDim <= 0 ||
        embedding.size() != static_cast<size_t>(vocabSize * modelDim) ||
        inputToken < 0 || inputToken >= vocabSize ||
        targetToken < 0 || targetToken >= vocabSize)
    {
        throw std::invalid_argument("embedding tied output dimension mismatch");
    }

    Tape tape;
    const std::vector<AValue> activeEmbedding = MakeParameters(tape, embedding);
    std::vector<double> hiddenValues(static_cast<size_t>(modelDim), 0.0);
    for (int d = 0; d < modelDim; ++d)
    {
        hiddenValues[static_cast<size_t>(d)] =
            embedding[static_cast<size_t>(inputToken * modelDim + d)];
    }
    const std::vector<AValue> hidden = MakeParameters(tape, hiddenValues);

    std::vector<AValue> logits(static_cast<size_t>(vocabSize), tape.Constant(0.0));
    for (int token = 0; token < vocabSize; ++token)
    {
        for (int d = 0; d < modelDim; ++d)
        {
            logits[static_cast<size_t>(token)] =
                Add(tape, logits[static_cast<size_t>(token)],
                    Mul(tape, hidden[static_cast<size_t>(d)],
                        activeEmbedding[static_cast<size_t>(token * modelDim + d)]));
        }
    }

    AValue loss;
    (void)CrossEntropyFromLogits(tape, logits, targetToken, &loss);
    tape.Backward(loss);

    DenseTransformerEmbeddingTiedOutputResult result;
    result.logits = ValuesOf(logits);
    result.loss = loss.value;
    result.hiddenGradient = GradientsOf(tape, hidden);
    result.outputEmbeddingGradient = GradientsOf(tape, activeEmbedding);
    result.embeddingGradient = result.outputEmbeddingGradient;
    for (int d = 0; d < modelDim; ++d)
    {
        result.embeddingGradient[static_cast<size_t>(inputToken * modelDim + d)] +=
            result.hiddenGradient[static_cast<size_t>(d)];
    }
    return result;
}

std::vector<DenseTransformerOverfitPoint> DenseTransformerReference::RunTinyOverfit(
    DenseTransformerModel model,
    const std::vector<int>& tokens,
    int steps,
    double learningRate)
{
    std::vector<DenseTransformerOverfitPoint> points;
    for (int step = 0; step <= steps; ++step)
    {
        DenseTransformerResult result = ForwardBackward(model, tokens);
        if (step == 0 || step == steps || step % 10 == 0)
        {
            points.push_back(DenseTransformerOverfitPoint{step, result.loss});
        }
        if (step == steps)
        {
            break;
        }

        for (size_t i = 0; i < model.tokenEmbedding.size(); ++i) model.tokenEmbedding[i] -= learningRate * result.gradients.tokenEmbedding[i];
        for (size_t i = 0; i < model.finalNormGain.size(); ++i) model.finalNormGain[i] -= learningRate * result.gradients.finalNormGain[i];
        for (size_t layerIndex = 0; layerIndex < model.layers.size(); ++layerIndex)
        {
            DenseTransformerLayerValues& layer = model.layers[layerIndex];
            const DenseTransformerLayerValues& gradient = result.gradients.layers[layerIndex];
            for (size_t i = 0; i < layer.attentionNormGain.size(); ++i) layer.attentionNormGain[i] -= learningRate * gradient.attentionNormGain[i];
            for (size_t i = 0; i < layer.wq.size(); ++i) layer.wq[i] -= learningRate * gradient.wq[i];
            for (size_t i = 0; i < layer.wk.size(); ++i) layer.wk[i] -= learningRate * gradient.wk[i];
            for (size_t i = 0; i < layer.wv.size(); ++i) layer.wv[i] -= learningRate * gradient.wv[i];
            for (size_t i = 0; i < layer.wo.size(); ++i) layer.wo[i] -= learningRate * gradient.wo[i];
            for (size_t i = 0; i < layer.ffnNormGain.size(); ++i) layer.ffnNormGain[i] -= learningRate * gradient.ffnNormGain[i];
            for (size_t i = 0; i < layer.wUp.size(); ++i) layer.wUp[i] -= learningRate * gradient.wUp[i];
            for (size_t i = 0; i < layer.bUp.size(); ++i) layer.bUp[i] -= learningRate * gradient.bUp[i];
            for (size_t i = 0; i < layer.wDown.size(); ++i) layer.wDown[i] -= learningRate * gradient.wDown[i];
            for (size_t i = 0; i < layer.bDown.size(); ++i) layer.bDown[i] -= learningRate * gradient.bDown[i];
        }
    }
    return points;
}

} // namespace Mina::Slm::Transformer
