# -*- coding: utf-8 -*-

# =============================================================================
# PROJECT     : Corporate Cash Flow & Predictive Analytics
# MODULE      : 00_ENVIRONMENT_CHECK
# AUTHOR      : Maxine Garcez, MBA
# INSTITUTION : USP/ESALQ
# PROGRAM     : MBA Data Science & Analytics
# VERSION     : 1.1.0
# DATE        : 2026-12-29
# ENVIRONMENT : Windows | Python | Spyder
#
# OBJECTIVE:
# Validate the computational environment, Python dependencies and project
# directory architecture before executing the financial data engineering,
# statistical analysis and predictive analytics pipeline.
#
# INPUT:
#     - Local operating system
#     - Python environment
#     - Installed Python libraries
#     - Project directory structure
#
# OUTPUT:
#     - Environment validation report
#     - Dependency validation report
#     - Directory validation report
#     - Consolidated execution status
#     - Persistent execution log
#
# METHODOLOGY:
# Perform deterministic environment and dependency checks to support
# computational reproducibility, project standardization and traceability.
# =============================================================================


# =============================================================================
# 01 - LIBRARY IMPORTS
# =============================================================================
# Import Python standard libraries for system inspection, directory
# management, dependency verification and execution monitoring.
# =============================================================================

import os
import sys
import platform
import importlib
import time

from pathlib import Path
from datetime import datetime


# =============================================================================
# 02 - PROJECT CONFIGURATION
# =============================================================================
# Resolve the project root from the SCRIPTS folder or an environment override.
# This preserves portability and avoids exposing machine-specific paths.
# =============================================================================

PROJECT_NAME = "Corporate Cash Flow & Predictive Analytics"
MODULE_NAME = "00_ENVIRONMENT_CHECK"
VERSION = "1.1.0"
AUTHOR = "Maxine Garcez, MBA"

ROOT = Path(os.environ.get("CASHFLOW_PROJECT_ROOT",
    str(Path(__file__).resolve().parents[1]))).resolve()

START_TIME = time.perf_counter()

REPORT_LINES = []
DEPENDENCY_RESULTS = []
DIRECTORY_RESULTS = []


# =============================================================================
# 03 - REPORTING FUNCTION
# =============================================================================
# Centralize console reporting and preserve execution messages in memory
# for subsequent export to the project log directory.
# =============================================================================

def report(message=""):
    """
    Display a message in the console and register it in the execution log.

    Parameters
    ----------
    message : str
        Message to be displayed and recorded.
    """

    message = str(message)

    print(message)
    REPORT_LINES.append(message)


# =============================================================================
# 04 - EXECUTION HEADER
# =============================================================================
# Display project identification, module metadata and execution timestamp
# to ensure traceability across development and validation activities.
# =============================================================================

report("=" * 90)
report(PROJECT_NAME.upper())
report("00 - ENVIRONMENT CHECK")
report("=" * 90)

report(f"Author          : {AUTHOR}")
report(f"Version         : {VERSION}")
report(f"Execution Date  : {datetime.now():%Y-%m-%d %H:%M:%S}")
report(f"Project Root    : {ROOT}")


# =============================================================================
# 05 - OPERATING SYSTEM AND PYTHON VALIDATION
# =============================================================================
# Identify the operating system, hardware architecture and Python runtime.
# These parameters support computational compatibility and reproducibility.
# =============================================================================

report("\n05 - OPERATING SYSTEM AND PYTHON VALIDATION")
report("-" * 90)

report(f"Operating System : {platform.system()}")
report(f"OS Release       : {platform.release()}")
report(f"OS Version       : {platform.version()}")
report(f"Architecture     : {platform.machine()}")
report(f"Processor        : {platform.processor()}")
report(f"Python Version   : {platform.python_version()}")
report(f"Python Compiler  : {platform.python_compiler()}")
report(f"Python Executable: {sys.executable}")
report(f"User Directory   : {Path.home()}")
report(f"Working Directory: {os.getcwd()}")


# =============================================================================
# 06 - DEPENDENCY CONFIGURATION
# =============================================================================
# Define the Python libraries required for the initial analytical pipeline.
#
# The selected libraries support:
#     - Financial data engineering
#     - Statistical analysis
#     - Time-series modeling
#     - Machine learning
#     - Data visualization
#     - API integration
#     - Excel file processing
#     - Model serialization
# =============================================================================

LIBRARIES = {
    "pandas":       "Financial data engineering and manipulation",
    "numpy":        "Numerical computing",
    "scipy":        "Scientific computing and statistical methods",
    "statsmodels":  "Econometrics and time-series analysis",
    "sklearn":      "Machine learning and predictive modeling",
    "matplotlib":   "Statistical and financial visualization",
    "seaborn":      "Exploratory data visualization",
    "plotly":       "Interactive financial visualization",
    "openpyxl":     "Excel data integration",
    "requests":     "External API integration",
    "joblib":       "Model serialization and persistence",
    "psutil":       "System resource monitoring"
}


# =============================================================================
# 07 - DEPENDENCY VALIDATION
# =============================================================================
# Dynamically import each required library and retrieve its installed
# version. Missing or incompatible dependencies are recorded without
# interrupting the complete environment validation process.
# =============================================================================

report("\n07 - DEPENDENCY VALIDATION")
report("-" * 90)

report(f"{'LIBRARY':<18} {'VERSION':<15} {'STATUS':<12} PURPOSE")
report("-" * 90)

for library, purpose in LIBRARIES.items():

    try:

        module = importlib.import_module(library)

        library_version = getattr(
            module,
            "__version__",
            "N/A"
        )

        status = "OK"

    except ModuleNotFoundError as error:

        library_version = "N/A"

        status = (
            "MISSING" if error.name == library else "ERROR"
        )

    except Exception:

        library_version = "N/A"
        status = "ERROR"

    DEPENDENCY_RESULTS.append({
        "library": library,
        "version": library_version,
        "status": status
    })

    report(
        f"{library:<18} "
        f"{library_version:<15} "
        f"{status:<12} "
        f"{purpose}"
    )


# =============================================================================
# 08 - HARDWARE AND MEMORY VALIDATION
# =============================================================================
# Identify available computational resources, including logical CPU cores,
# physical memory and available disk storage.
#
# This information supports future decisions regarding dataset size,
# computational complexity and predictive model execution.
# =============================================================================

report("\n08 - HARDWARE AND MEMORY VALIDATION")
report("-" * 90)

try:

    import psutil

    memory = psutil.virtual_memory()

    disk = psutil.disk_usage(str(ROOT.anchor))

    report(f"Physical CPU Cores : {psutil.cpu_count(logical=False)}")
    report(f"Logical CPU Cores  : {psutil.cpu_count(logical=True)}")

    report(f"Total RAM          : {memory.total / 1024**3:.2f} GB")
    report(f"Available RAM      : {memory.available / 1024**3:.2f} GB")
    report(f"RAM Usage          : {memory.percent:.2f}%")

    report(f"Total Disk Space   : {disk.total / 1024**3:.2f} GB")
    report(f"Free Disk Space    : {disk.free / 1024**3:.2f} GB")

except ImportError:

    report("[WARNING] psutil is not installed.")

except Exception as error:

    report(f"[WARNING] Hardware validation error: {error}")


# =============================================================================
# 09 - DIRECTORY ARCHITECTURE CONFIGURATION
# =============================================================================
# Define the expected project architecture.
#
# The directory structure separates raw data, processed data, analytical
# scripts, predictive models, reports, documentation and publication assets.
# =============================================================================

DIRECTORIES = {

    "CONFIG": "Centralized project configuration",

    "DATA": "Centralized data repository",
    "DATA/RAW": "Original unprocessed datasets",
    "DATA/PROCESSED": "Transformed and validated datasets",
    "DATA/EXTERNAL": "External data sources and API datasets",

    "SCRIPTS": "Python development modules",

    "MODELS": "Trained predictive models",

    "OUTPUT": "Analytical results",
    "OUTPUT/FORECAST": "Cash flow forecasting results",
    "OUTPUT/REPORTS": "Financial and analytical reports",
    "OUTPUT/CHARTS": "Static and interactive visualizations",
    "OUTPUT/METRICS": "Model performance and validation metrics",

    "LOGS": "Execution logs and traceability",

    "DOCS": "Technical and academic documentation",

    "PUBLICATION": "Project publication materials",
    "PUBLICATION/GITHUB": "GitHub repository publication assets",
    "PUBLICATION/LINKEDIN": "Professional publication materials",
    "PUBLICATION/INSTAGRAM": "Visual and social media materials"
}


# =============================================================================
# 10 - DIRECTORY VALIDATION
# =============================================================================
# Verify whether each expected project directory exists.
#
# This module performs validation only. Missing directories are reported
# rather than automatically created, preserving control over the existing
# project architecture.
# =============================================================================

report("\n10 - DIRECTORY VALIDATION")
report("-" * 90)

root_valid = ROOT.is_dir()

report(f"Project Root Status: {'OK' if root_valid else 'MISSING'}")
report("-" * 90)

for folder, purpose in DIRECTORIES.items():

    directory_path = ROOT / folder

    status = "OK" if directory_path.is_dir() else "MISSING"

    DIRECTORY_RESULTS.append({
        "directory": folder,
        "status": status
    })

    report(f"[{status:<7}] {folder:<28} {purpose}")


# =============================================================================
# 11 - CONSOLIDATED VALIDATION METRICS
# =============================================================================
# Calculate dependency availability and directory completeness indicators.
#
# These metrics provide an objective assessment of project readiness
# before subsequent data collection and analytical development.
# =============================================================================

total_libraries = len(DEPENDENCY_RESULTS)

available_libraries = sum(
    result["status"] == "OK"
    for result in DEPENDENCY_RESULTS
)

missing_libraries = sum(
    result["status"] == "MISSING"
    for result in DEPENDENCY_RESULTS
)

error_libraries = sum(
    result["status"] == "ERROR"
    for result in DEPENDENCY_RESULTS
)

total_directories = len(DIRECTORY_RESULTS)

available_directories = sum(
    result["status"] == "OK"
    for result in DIRECTORY_RESULTS
)

missing_directories = total_directories - available_directories

dependency_coverage = (
    available_libraries / total_libraries
) * 100

directory_coverage = (
    available_directories / total_directories
) * 100


# =============================================================================
# 12 - EXECUTION SUMMARY
# =============================================================================
# Consolidate environment readiness indicators and determine whether
# the project is ready for the next development module.
# =============================================================================

report("\n12 - EXECUTION SUMMARY")
report("=" * 90)

report(f"Total Libraries         : {total_libraries}")
report(f"Available Libraries     : {available_libraries}")
report(f"Missing Libraries       : {missing_libraries}")
report(f"Dependency Errors       : {error_libraries}")
report(f"Dependency Coverage     : {dependency_coverage:.2f}%")

report("-" * 90)

report(f"Total Directories       : {total_directories}")
report(f"Available Directories   : {available_directories}")
report(f"Missing Directories     : {missing_directories}")
report(f"Directory Coverage      : {directory_coverage:.2f}%")

report("-" * 90)

elapsed_time = time.perf_counter() - START_TIME

report(f"Execution Time          : {elapsed_time:.2f} seconds")

if (
    root_valid
    and missing_libraries == 0
    and error_libraries == 0
    and missing_directories == 0
):

    FINAL_STATUS = "READY"

else:

    FINAL_STATUS = "REVIEW REQUIRED"

report(f"Final Status            : {FINAL_STATUS}")

report("=" * 90)


# =============================================================================
# 13 - EXECUTION LOG EXPORT
# =============================================================================
# Persist the complete validation report in the LOGS directory.
#
# Timestamped execution logs preserve historical validation evidence
# without overwriting previous reports.
# =============================================================================

if (ROOT / "LOGS").is_dir():

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    log_file = (
        ROOT
        / "LOGS"
        / f"00_ENVIRONMENT_CHECK_{timestamp}.txt"
    )

    try:

        report(f"\nLog File: {log_file}")

        log_file.write_text(
            "\n".join(REPORT_LINES),
            encoding="utf-8"
        )

        print("[OK] Execution log successfully saved.")

    except OSError as error:

        print(f"[WARNING] Log export failed: {error}")

else:

    print("[WARNING] LOGS directory not found.")


# =============================================================================
# END OF MODULE
# =============================================================================