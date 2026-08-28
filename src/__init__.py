"""SINDy-ALTAYR: Nonlinear dynamics identification for the ALTAYR PBTES system.

This package provides data loading, exploration, POD-based dimensionality
reduction, and SINDy-based model discovery for the packed-bed thermal energy
storage (PBTES) experimental facility at PSA-CIEMAT (ALTAYR). The system
operates with air as heat transfer fluid and ceramic filler, instrumented
with approximately 100 temperature sensors distributed axially and radially.

Submodules
----------
load_altayr : Load and validate raw ALTAYR experimental data files.
explore_data : Phase identification and experiment cataloging utilities.
pod_analysis : Proper orthogonal decomposition for modal analysis.
"""
