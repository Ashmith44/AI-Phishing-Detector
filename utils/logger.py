"""
Custom Logging Module.
Ensures uniform log formatting across the entire application.
"""
import logging
import sys

def get_logger(name: str) -> logging.Logger:
    """
    Configures and returns a logger instance.
    
    Args:
        name (str): The name of the module requesting the logger.
        
    Returns:
        logging.Logger: Configured logger object.
    """
    logger = logging.getLogger(name)
    
    # Prevent duplicate logs if logger is already configured
    if logger.hasHandlers():
        return logger

    logger.setLevel(logging.DEBUG)

    # Standardizing the log format
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    # Console Handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(logging.INFO)

    # File Handler
    file_handler = logging.FileHandler("app.log")
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.DEBUG)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger