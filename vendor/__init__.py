"""Workflow 3, Vendor: a standalone CRM extractor (PROJECT-DESCRIPTION §10).

Document in, validated `VendorExtractionResult` out. It imports nothing from `agent/`
or `server/`: deleting the agent graph leaves it working (§10, "Hints").
"""

from vendor.extractor import VendorExtractionError, extract

__all__ = ["extract", "VendorExtractionError"]
