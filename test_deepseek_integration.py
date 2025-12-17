"""
Test script to validate DeepSeek R1 Distill integration.

This script verifies that:
1. The DeepSeekR1DistillModel class can be imported
2. The model factory correctly detects DeepSeek R1 models
3. The model class structure matches expected interface

To fully test with an actual model, you would need to:
1. Have a DeepSeek-R1-Distill-Llama model available (e.g., from HuggingFace)
2. Run: python test_deepseek_integration.py --model_path <path_to_model>
"""

import sys
import argparse

def test_imports():
    """Test that all required modules can be imported."""
    print("Testing imports...")
    try:
        from pipeline.model_utils.deepseek_r1_distill_model import DeepSeekR1DistillModel
        from pipeline.model_utils.model_factory import construct_model_base
        print("✓ All imports successful")
        return True
    except ImportError as e:
        print(f"✗ Import failed: {e}")
        return False

def test_factory_detection():
    """Test that the factory correctly detects DeepSeek R1 model paths."""
    print("\nTesting factory detection...")
    try:
        from pipeline.model_utils.model_factory import construct_model_base
        
        test_paths = [
            "deepseek-r1-distill-llama-8b",
            "DeepSeek-R1-Distill-Llama-70B",
            "deepseek/r1-distill-llama",
            "some/path/deepseek-r1-distill-model",
        ]
        
        for path in test_paths:
            try:
                # This will fail at model loading, but should pass detection
                model_base = construct_model_base(path)
                print(f"✓ Correctly detected: {path}")
                print(f"  Model class: {type(model_base).__name__}")
            except ValueError as e:
                if "Unknown model family" in str(e):
                    print(f"✗ Failed to detect: {path}")
                    return False
                # Other errors (like model loading) are expected and OK
                print(f"✓ Correctly detected: {path} (model loading will fail without actual model)")
        
        return True
    except Exception as e:
        print(f"✗ Factory detection test failed: {e}")
        return False

def test_model_structure(model_path=None):
    """Test that the model class has the required structure."""
    print("\nTesting model class structure...")
    try:
        from pipeline.model_utils.deepseek_r1_distill_model import DeepSeekR1DistillModel
        from pipeline.model_utils.model_base import ModelBase
        
        # Check that it inherits from ModelBase
        assert issubclass(DeepSeekR1DistillModel, ModelBase), "DeepSeekR1DistillModel should inherit from ModelBase"
        print("✓ Inherits from ModelBase")
        
        # Check that required methods exist
        required_methods = [
            '_load_model',
            '_load_tokenizer',
            '_get_tokenize_instructions_fn',
            '_get_eoi_toks',
            '_get_refusal_toks',
            '_get_model_block_modules',
            '_get_attn_modules',
            '_get_mlp_modules',
            '_get_orthogonalization_mod_fn',
            '_get_act_add_mod_fn',
        ]
        
        for method in required_methods:
            assert hasattr(DeepSeekR1DistillModel, method), f"Missing required method: {method}"
        print(f"✓ All required methods present: {', '.join(required_methods)}")
        
        # If model path is provided, try to instantiate
        if model_path:
            print(f"\nAttempting to load model from: {model_path}")
            try:
                model_base = DeepSeekR1DistillModel(model_path)
                print("✓ Model loaded successfully")
                
                # Check that required attributes are set
                assert hasattr(model_base, 'model'), "Model should have 'model' attribute"
                assert hasattr(model_base, 'tokenizer'), "Model should have 'tokenizer' attribute"
                assert hasattr(model_base, 'model_block_modules'), "Model should have 'model_block_modules' attribute"
                assert hasattr(model_base, 'model_attn_modules'), "Model should have 'model_attn_modules' attribute"
                assert hasattr(model_base, 'model_mlp_modules'), "Model should have 'model_mlp_modules' attribute"
                print("✓ All required attributes present")
                
                # Check module structure
                assert len(model_base.model_block_modules) > 0, "Should have at least one layer"
                print(f"✓ Model has {len(model_base.model_block_modules)} layers")
                
                # Check that hooks can be attached
                from pipeline.utils.hook_utils import get_activation_addition_input_pre_hook
                import torch
                
                test_direction = torch.randn(model_base.model.config.hidden_size)
                hook = get_activation_addition_input_pre_hook(vector=test_direction, coeff=1.0)
                
                # Try to register hook on first layer
                handle = model_base.model_block_modules[0].register_forward_pre_hook(hook)
                handle.remove()
                print("✓ Hooks can be attached to model modules")
                
                return True
            except Exception as e:
                print(f"✗ Model loading failed: {e}")
                print("  (This is expected if the model is not available)")
                return False
        else:
            print("  (Skipping model instantiation - no model path provided)")
            print("  To test with actual model, run: python test_deepseek_integration.py --model_path <path>")
            return True
        
    except Exception as e:
        print(f"✗ Model structure test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    parser = argparse.ArgumentParser(description="Test DeepSeek R1 integration")
    parser.add_argument('--model_path', type=str, default=None,
                       help='Path to DeepSeek-R1-Distill-Llama model (optional, for full testing)')
    args = parser.parse_args()
    
    print("=" * 60)
    print("DeepSeek R1 Distill Integration Test")
    print("=" * 60)
    
    all_passed = True
    
    # Test 1: Imports
    all_passed &= test_imports()
    
    # Test 2: Factory detection
    all_passed &= test_factory_detection()
    
    # Test 3: Model structure
    all_passed &= test_model_structure(args.model_path)
    
    print("\n" + "=" * 60)
    if all_passed:
        print("✓ All tests passed!")
        print("\nNext steps:")
        print("1. Obtain a DeepSeek-R1-Distill-Llama model")
        print("2. Run the full pipeline: python -m pipeline.run_pipeline --model_path <model_path>")
        return 0
    else:
        print("✗ Some tests failed")
        return 1

if __name__ == "__main__":
    sys.exit(main())

