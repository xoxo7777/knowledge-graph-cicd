"""SAP integration configuration summary."""
import logging
import os

logger = logging.getLogger(__name__)


def print_sap_config_status():
    """Log which SAP integrations are active vs. using local fallbacks."""
    ai_core_configured = all([
        os.getenv("SAP_AI_CORE_BASE_URL"),
        os.getenv("SAP_AI_CORE_TOKEN"),
        os.getenv("SAP_AI_CORE_DEPLOYMENT_ID"),
    ])
    hana_configured = all([
        os.getenv("HANA_HOST"),
        os.getenv("HANA_USER"),
        os.getenv("HANA_PASSWORD"),
    ])
    logger.info("SAP AI Core embeddings: %s", "ACTIVE" if ai_core_configured else "FALLBACK (local sentence-transformers)")
    logger.info("SAP HANA Vector Engine: %s", "ACTIVE" if hana_configured else "FALLBACK (local SQLite)")


# Placeholder env vars — set these for real SAP connectivity:
# SAP_AI_CORE_BASE_URL=https://api.ai.prod.us-east-1.aws.ml.hana.ondemand.com
# SAP_AI_CORE_TOKEN=<bearer-token-from-service-key>
# SAP_AI_CORE_DEPLOYMENT_ID=<your-deployment-id>
# SAP_AI_CORE_RESOURCE_GROUP=default
# HANA_HOST=<your-hana-instance>.hana.ondemand.com
# HANA_PORT=443
# HANA_USER=<db-user>
# HANA_PASSWORD=<PLACEHOLDER>
