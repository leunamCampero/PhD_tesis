"""Welfare (social cost-benefit) model of cycling-network investments in Grenoble.

Demand comes from the LTS / MLCC bike mode-share model of the ``Backup`` repository (all-trip share
as a function of the cumulative budget); this package turns that share into money: user surplus
(logit log-sum), health (WHO HEAT), road safety (BAAC crashes), car externalities (French official
values) and public costs, and optimises how much to invest and when.
"""
