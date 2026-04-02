"""
Validate code syntax and structure without running
"""
import ast
import sys
from pathlib import Path


def validate_python_file(file_path: Path) -> bool:
    """Validate Python file syntax"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            code = f.read()
        ast.parse(code)
        return True
    except SyntaxError as e:
        print(f"  ✗ Syntax error: {e}")
        return False
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


def main():
    project_root = Path(__file__).parent.parent
    
    print("="*60)
    print("Code Validation")
    print("="*60)
    
    # Files to validate
    files_to_check = [
        # Data module
        "data/__init__.py",
        "data/dataset.py",
        "data/transforms.py",
        # Models
        "models/__init__.py",
        "models/clip_zero_shot.py",
        "models/coop.py",
        "models/cocoop.py",
        # Engine
        "engine/__init__.py",
        "engine/trainer.py",
        "engine/evaluator.py",
        # Utils
        "utils/__init__.py",
        "utils/logger.py",
        "utils/metrics.py",
        # Scripts
        "scripts/download_dataset.py",
        "scripts/run_clip_baseline.py",
        "scripts/train_coop.py",
        "scripts/train_cocoop.py",
    ]
    
    all_valid = True
    
    for file_path in files_to_check:
        full_path = project_root / file_path
        print(f"\nChecking {file_path}...")
        
        if not full_path.exists():
            print(f"  ✗ File not found")
            all_valid = False
            continue
        
        if validate_python_file(full_path):
            print(f"  ✓ Syntax valid")
        else:
            all_valid = False
    
    print("\n" + "="*60)
    if all_valid:
        print("✓ All files passed syntax validation!")
    else:
        print("✗ Some files have errors")
    print("="*60)
    
    return 0 if all_valid else 1


if __name__ == "__main__":
    sys.exit(main())
