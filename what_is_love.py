import os
import sys
import time
import logging
from pathlib import Path
import importlib.util


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("pipeline.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent


def import_module_from_file(file_path):
    """Import a module from file path"""
    module_name = os.path.splitext(os.path.basename(file_path))[0]
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_script(script_path):
    """Run a script and handle its result"""
    start_time = time.time()
    logger.info(f"Starting to look for love...")

    try:
        module = import_module_from_file(script_path)
        success = module.main()

        if success:
            elapsed = time.time() - start_time
            logger.info(
                f"Successfully found love in {elapsed:.2f} seconds")
            return True
        else:
            logger.error(f"Failed to find love")
            return False
    except Exception as e:
        logger.exception(f"Error running script: {str(e)}")
        return False


def main():
    """Runs looking_for_love.py"""
    logger.info("Starting up...")

    full_path = BASE_DIR / "src/looking_for_love.py"

    if not full_path.exists():
        logger.error(f"Script not found: {full_path}")
        return False

    success = run_script(full_path)
    if not success:
        logger.error(
            f"Script failed. Stopping execution.")
        return False

    logger.info("Script completed successfully!")
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)