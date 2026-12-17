from dataclasses import dataclass, field

@dataclass
class MetricInfo:
    key: str
    display_name: str
    unit: str | None
    higher_is_better: bool | None
    comparison_chart_type: str  # "grouped_bar" or "horizontal_bar"

@dataclass
class ComparisonGroup:
    group_id: str
    chart_type: str  # "grouped_bar" or "horizontal_bar"
    metrics: list[_MetricInfo] = field(default_factory=list)