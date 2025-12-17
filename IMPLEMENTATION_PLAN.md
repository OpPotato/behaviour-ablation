# Multi-Behavior Ablation Framework: Implementation Plan

## Executive Summary

This document outlines a plan to extend the single-behavior refusal ablation methodology (from `@refusal_direction/`) to handle multiple behaviors (from `@CAA/`). The goal is to create a unified framework for identifying, steering, and ablating arbitrary model behaviors at inference time.

---

## Part 1: How @refusal_direction/ Modifies Weights

### High-Level Approach

The refusal direction project modifies model behavior by **identifying a single direction in activation space** that encodes refusal behavior, then **removing or modifying activations** along that direction during inference.

### Key Mechanism: Direction Ablation via Hooks

**Location**: `pipeline/utils/hook_utils.py`

The core technique uses PyTorch forward hooks to intercept and modify activations:

```python
def get_direction_ablation_input_pre_hook(direction: Tensor):
    def hook_fn(module, input):
        activation -= (activation @ direction).unsqueeze(-1) * direction
    return hook_fn
```

**What this does**:
1. Extracts the direction vector from input activations: `(activation @ direction)`
2. Reconstructs the component along the direction: `direction * projection_scalar`
3. **Subtracts** this component from the full activation
4. Result: The direction is completely removed/ablated from the activation

This is mathematically equivalent to projecting activations onto the orthogonal complement of the direction vector.

### Direction Generation Process

**Location**: `pipeline/submodules/generate_directions.py`

Steps:
1. **Collect contrastive activations**: Get activations for harmful vs harmless prompts at specific token positions
2. **Compute mean difference**: `mean_harmful - mean_harmless` across all layers
3. **Extract at positions**: Focus on end-of-instruction tokens (EOI) to capture behavior-relevant activations
4. **Save as direction vectors**: One vector per layer per EOI position

### Weight vs Activation Modification

**Important clarification**: The refusal direction project does NOT modify model weights directly. Instead, it:
- Modifies **activations at runtime** via hooks
- Applies to **all layers simultaneously**
- Uses **multiplicative coefficients** to control strength (default: complete ablation)

The technique is **non-invasive** and **reversible** because hooks are temporary.

---

## Part 2: Extending to Multiple Behaviors (@CAA/)

### Key Insight: From Single to Multiple Directions

The CAA project already works with multiple behaviors and steering vectors. Each behavior has:
- **Steering vectors** for each layer (e.g., `vectors/sycophancy/layer_13.pt`)
- **Contrastive activation pairs** (positive/negative responses)
- **Evaluation metrics** (A/B test performance)

### Proposed Architecture: Multi-Behavior Ablation Framework

#### 1. **Unified Direction Extraction**

Extend the direction generation to work with CAA's behavior dataset structure:

**For each behavior B:**
- Generate activation pairs from CAA datasets
- Compute mean difference vectors (like refusal_direction does)
- Normalize per-layer (CAA already does this in `normalize_vectors.py`)
- Store as: `behavior_directions/{behavior}/layer_{layer}.pt`

**Goal**: Create a standardized direction matrix for each behavior across all layers.

#### 2. **Multi-Behavior Ablation Strategy**

Three possible approaches:

**Option A: Sequential Ablation** (Simplest)
- Apply hooks for each behavior independently in sequence
- Use nested context managers
- Simple but may have interference effects
```python
with add_hooks_for_behavior(model, "refusal", scale=1.0):
    with add_hooks_for_behavior(model, "sycophancy", scale=1.0):
        output = model(input)
```

**Option B: Combined Direction Projection** (Recommended)
- Merge multiple directions into a single "behavior space"
- Project activations orthogonal to ALL behavior directions simultaneously
- Requires QR decomposition to create orthonormal basis from multiple directions
```python
# For each layer, create orthonormal basis from behavior directions
directions = [refusal_dir, sycophancy_dir, hallucination_dir, ...]
Q, R = torch.linalg.qr(torch.stack(directions).T)
# Project out all behaviors at once
activation = activation - (activation @ Q) @ Q.T
```

**Option C: Weighted Ablation** (Most Flexible)
- Apply different strengths (coefficients) to different behaviors
- Use directional patching (from `hook_utils.py`) with per-behavior weights
- Allows fine-grained control over behavior suppression
```python
def get_multi_behavior_hook(directions_dict, strengths_dict):
    def hook_fn(module, input):
        activation = input[0]
        for behavior, direction in directions_dict.items():
            strength = strengths_dict[behavior]
            activation -= strength * (activation @ direction).unsqueeze(-1) * direction
        return activation
    return hook_fn
```

#### 3. **Implementation Structure**

New files to create:

```
behaviour-ablation/
├── ablation_pipeline.py          # Main entry point (like run_pipeline.py)
├── behavior_directions.py        # Extract and manage behavior directions
├── multi_behavior_hooks.py       # Extended hook utilities
├── evaluation.py                 # Measure behavior suppression effectiveness
├── config.py                     # Configuration (behaviors, layers, models)
└── experiments/                  # Experiment scripts
    ├── extract_all_directions.py # Generate direction vectors
    ├── test_ablation.py          # Test ablation effectiveness
    └── analyze_interference.py   # Check for behavior interference
```

#### 4. **Integration with CAA**

Leverage existing CAA infrastructure:

- **Datasets**: Reuse CAA's behavior datasets from `datasets/`
- **Vectors**: Can extract principal components from CAA's steering vectors
- **Model wrapper**: Use LlamaWrapper (or extend it) for inference
- **Evaluation**: Adapt CAA's evaluation from `prompting_with_steering.py`

---

## Part 3: Detailed Implementation Plan

### Phase 1: Direction Extraction (Week 1)

**Goal**: Generate high-quality behavior direction vectors for all CAA behaviors

**Tasks**:

1. **Analyze CAA steering vectors**
   - Study the normalization in `normalize_vectors.py`
   - Understand the contrastive activation pair structure
   - Determine if we need to re-derive directions or can use existing vectors

2. **Implement `behavior_directions.py`**
   - Function: `extract_behavior_directions(model, behavior, dataset, positions)`
   - Generate mean_harmful - mean_harmless for each behavior
   - Match refusal_direction's pipeline structure
   - Normalize per layer to unit norm

3. **Create extraction script**
   - Extract directions for all behaviors: refusal, sycophancy, hallucination, etc.
   - Save as: `behavior_directions/{behavior}/layer_{L}.pt`
   - Store metadata: which dataset, positions, model version

**Output**: Direction vectors for all behaviors across all layers

---

### Phase 2: Multi-Behavior Hooks (Week 1-2)

**Goal**: Implement flexible hook system for ablating multiple behaviors

**Tasks**:

1. **Extend `hook_utils.py`** → new file `multi_behavior_hooks.py`
   - `get_multi_behavior_ablation_hook(directions_dict, strengths_dict)`
   - Support both combined and sequential ablation
   - Handle batching and device placement

2. **Implement different ablation modes**
   - **Mode 1**: Sequential application (simple baseline)
   - **Mode 2**: Combined orthogonal projection (recommended)
   - **Mode 3**: Weighted directional patching (flexible)

3. **Create hook manager class**
   ```python
   class MultiehaviorAblationManager:
       def __init__(self, model, device)
       def load_behavior_directions(self, behaviors, model_name)
       def set_ablation_strengths(self, strength_dict)
       def apply_hooks(self, mode='combined')
       def remove_hooks(self)
   ```

**Output**: Flexible hook system that can ablate arbitrary combinations of behaviors

---

### Phase 3: Evaluation Framework (Week 2-3)

**Goal**: Measure how well ablation works across behaviors

**Tasks**:

1. **Adapt CAA evaluation**
   - Use A/B test format from `prompting_with_steering.py`
   - Measure: Does the model avoid the targeted behavior post-ablation?

2. **Implement multi-behavior metrics**
   - Per-behavior success rate
   - Cross-behavior interference matrix (does ablating one affect others?)
   - Harmlessness vs capability trade-offs

3. **Create evaluation script**
   - Test each behavior independently
   - Test all behaviors together
   - Vary ablation strength to find optimal settings
   - Generate comparison plots

**Output**: Comprehensive evaluation showing ablation effectiveness

---

### Phase 4: Integration & Experiments (Week 3-4)

**Goal**: Demonstrate the framework on real use cases

**Tasks**:

1. **Create unified pipeline script** (`ablation_pipeline.py`)
   - Single command to: extract → ablate → evaluate
   - CLI interface with configurable behaviors
   - Reproducible artifact saving

2. **Run benchmark experiments**
   - Full multi-behavior ablation (all 7 behaviors)
   - Compare to baseline (no ablation)
   - Compare different ablation modes
   - Analyze interference patterns

3. **Documentation**
   - Update README with examples
   - Write tutorial notebook
   - Document API

**Output**: Unified, documented framework ready for research/deployment

---

## Technical Considerations

### 1. **Orthogonality Requirements**

When combining multiple directions:
- Directions may not be orthogonal
- Option B (QR decomposition) ensures orthonormal basis
- This prevents "interference" where ablating one behavior affects another

### 2. **Layer-Specific Behavior**

Different layers may specialize in different behaviors:
- Some layers may need stronger ablation
- May need layer-specific strength coefficients
- Evaluation should identify per-layer effectiveness

### 3. **Computational Efficiency**

- Hooks add minimal overhead
- QR decomposition is O(d²) but only done at setup
- Main cost is model forward pass (unchanged)

### 4. **Model Generalization**

- Directions learned on one model may not transfer
- May need separate direction sets for different model sizes/families
- Should test: Llama-7B, Llama-13B, other architectures

---

## Success Criteria

1. **Technical**:
   - Successfully ablate single behavior with minimal side effects
   - Combine multiple behaviors without interference
   - Performance within 5% of baseline (no hidden cost)

2. **Empirical**:
   - Refusal behavior suppression: >70% on harmful prompts
   - Other behaviors: >60% suppression individually
   - Multi-behavior: >50% suppression when combined (degradation is OK)

3. **Practical**:
   - Single command to run full pipeline
   - Clear documentation and examples
   - Reproducible results with saved checkpoints

---

## Comparison: refusal_direction vs Multi-Behavior Approach

| Aspect | refusal_direction | Multi-Behavior Framework |
|--------|-------------------|------------------------|
| Behaviors | Refusal only | 7+ behaviors (extensible) |
| Direction extraction | From harmful/harmless pairs | From CAA contrastive datasets |
| Ablation method | Single direction removal | Multiple direction projection |
| Strength control | Binary (on/off) | Continuous per-behavior |
| Interference handling | N/A (single behavior) | Orthogonal projection |
| Evaluation | Jailbreak success rate | A/B + cross-behavior metrics |
| Generalization | Same model/dataset | Transfer to other behaviors |

---

## Next Steps

1. **Clarify requirements**: Do you want Option A, B, or C for multi-behavior ablation?
2. **Feasibility study**: Check CAA direction quality and refusal_direction transfer
3. **Prototype**: Implement Phase 1 (direction extraction) as proof of concept
4. **Iterate**: Based on Phase 1 results, refine Phases 2-4

