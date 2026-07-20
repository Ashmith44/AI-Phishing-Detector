from backend.core.config import settings
from utils.logger import get_logger

logger = get_logger(__name__)
logger.info(f"Successfully started {settings.PROJECT_NAME}!")