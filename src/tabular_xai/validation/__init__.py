"""Nested stratified validation infrastructure."""
from .splits import InnerSplit, OuterSplit, NestedPlan
from .integrity import validate_plan
from .nested_cv import build_nested_plan, prepare_fold, prepare_inner_folds
from .persistence import membership_frame, write_plan, read_plan
