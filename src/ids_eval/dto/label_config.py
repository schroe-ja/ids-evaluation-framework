from typing import List, Optional

from pydantic import BaseModel


class TimeWindow(BaseModel):
    label: str
    start: Optional[str] = None
    end: Optional[str] = None
    src_ips: Optional[List[str]] = []
    dst_ips: Optional[List[str]] = []
    default: Optional[bool] = False
