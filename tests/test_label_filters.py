"""The two label-quality filters in data_prep: the affinity value ceiling and the
per-compound duplicate-measurement outlier removal.

Both run inside aggregate(), before the weighted mean, and both delete real rows, so
what matters is not only that they catch what they are aimed at but that they leave
everything else alone.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
import data_prep as dp


def rows(target, activity_type, values, n_measurements=None, source='bindingdb_hdac8.tsv',
         smiles='CCO'):
    """One canonical_smiles group in the shape aggregate() receives."""
    n = n_measurements if n_measurements is not None else [1] * len(values)
    return pd.DataFrame({
        'compound_name': ['test compound'] * len(values),
        'canonical_smiles': [smiles] * len(values),
        'target': [target] * len(values),
        'activity_type': [activity_type] * len(values),
        'activity_value': list(values),
        'activity_qualifier': ['='] * len(values),
        'source_file': [source] * len(values),
        'source_name': ['test'] * len(values),
        'n_measurements': n,
    })


# --------------------------------------------------------------------------
# Value ceiling
# --------------------------------------------------------------------------
def test_a_value_past_the_ceiling_is_dropped():
    sub = rows('HDAC8', 'IC50', [100.0, 93_325_430.0])
    kept = dp.apply_ceiling_filter(sub, 'HDAC8', 'IC50')
    assert list(kept['activity_value']) == [100.0]


def test_a_value_sitting_exactly_on_the_ceiling_is_kept():
    """Valproic acid's HDAC6 rows land on 1,000,000 nM exactly and are real weak
    measurements, so the comparison is strictly above, not at or above."""
    sub = rows('HDAC6', 'IC50', [1_000_000.0])
    kept = dp.apply_ceiling_filter(sub, 'HDAC6', 'IC50')
    assert len(kept) == 1


def test_docking_scores_are_never_subject_to_the_ceiling():
    sub = rows('HDAC8', 'docking_score', [-9.5, -2.0])
    kept = dp.apply_ceiling_filter(sub, 'HDAC8', 'docking_score')
    assert len(kept) == 2


def test_the_ceiling_logs_what_it_removed():
    log = []
    sub = rows('HDAC1', 'IC50', [100.0, 4_100_000.0])
    dp.apply_ceiling_filter(sub, 'HDAC1', 'IC50', ceiling_log=log)
    assert log[0]['rows_removed'] == 1
    assert log[0]['max_value_removed'] == 4_100_000.0
    assert log[0]['compounds_removed'] == 0   # the compound keeps its other measurement


def test_a_compound_whose_only_row_is_corrupt_is_counted_as_dropped():
    log = []
    sub = rows('HDAC1', 'IC50', [4_100_000.0])
    dp.apply_ceiling_filter(sub, 'HDAC1', 'IC50', ceiling_log=log)
    assert log[0]['compounds_removed'] == 1


# --------------------------------------------------------------------------
# Per-compound outlier removal
# --------------------------------------------------------------------------
def with_values(sub):
    sub = sub.copy()
    sub['value'] = dp.to_output_value(sub, sub['activity_type'].iloc[0])
    return sub


def test_a_unit_scale_error_is_removed():
    """SAHA-shaped: a group clustered near 30 nM with one row three orders out."""
    sub = with_values(rows('HDAC6', 'IC50', [29.0, 31.0, 25.0, 40.0, 33.0, 0.002]))
    kept = dp.apply_outlier_removal(sub, 'HDAC6', 'IC50')
    assert 0.002 not in set(kept['activity_value'])
    assert len(kept) == 5


def test_tied_values_do_not_turn_ordinary_scatter_into_an_outlier():
    """The entinostat HDAC1 group: three copies of one 2,000 nM value pin the median
    and collapse the MAD. Without a MAD floor the two most potent measurements, which
    are the ones nearest the literature value, are the ones thrown away."""
    sub = with_values(rows('HDAC1', 'IC50', [13.0, 138.0, 460.0, 2000.0, 2000.0,
                                             2000.0, 3050.0]))
    kept = dp.apply_outlier_removal(sub, 'HDAC1', 'IC50')
    assert len(kept) == 7
    assert 13.0 in set(kept['activity_value'])


def test_a_near_duplicate_replicate_survives_a_group_of_identical_values():
    """MAD is exactly zero here. Nothing in this group is an outlier."""
    sub = with_values(rows('HDAC1', 'IC50', [3000.0, 3000.0, 3000.0, 3000.0, 3140.0]))
    kept = dp.apply_outlier_removal(sub, 'HDAC1', 'IC50')
    assert len(kept) == 5


def test_groups_below_the_minimum_size_pass_through_untouched():
    sub = with_values(rows('HDAC8', 'IC50', [30.0, 33.0, 0.002]))
    kept = dp.apply_outlier_removal(sub, 'HDAC8', 'IC50')
    assert len(kept) == 3


def test_the_mad_floor_sets_a_minimum_removable_deviation():
    """z_threshold * mad_floor / 0.6745 is 2.59 log units at the defaults, so a point
    two log units from the median stays no matter how tight the group is."""
    values = [100.0] * 6 + [1.0]     # 1 nM is 2.0 log units from a 100 nM median
    sub = with_values(rows('HDAC8', 'IC50', values))
    kept = dp.apply_outlier_removal(sub, 'HDAC8', 'IC50')
    assert len(kept) == 7


def test_removal_is_symmetric_about_the_median():
    too_weak = with_values(rows('HDAC6', 'IC50', [29.0, 31.0, 25.0, 40.0, 33.0, 82_000.0]))
    too_potent = with_values(rows('HDAC6', 'IC50', [29.0, 31.0, 25.0, 40.0, 33.0, 0.002]))
    assert len(dp.apply_outlier_removal(too_weak, 'HDAC6', 'IC50')) == 5
    assert len(dp.apply_outlier_removal(too_potent, 'HDAC6', 'IC50')) == 5


def test_the_outlier_log_records_how_far_out_the_removed_points_were():
    log = []
    sub = with_values(rows('HDAC6', 'IC50', [29.0, 31.0, 25.0, 40.0, 33.0, 0.002]))
    dp.apply_outlier_removal(sub, 'HDAC6', 'IC50', outlier_log=log)
    assert log[0]['rows_removed'] == 1
    assert log[0]['min_deviation_removed'] > 2.59
    assert log[0]['mad_floor'] == dp.DEFAULT_OUTLIER_MAD_FLOOR


@pytest.mark.parametrize('mad_floor,expected_kept', [(0.0, 6), (0.5, 7)])
def test_dropping_the_mad_floor_reintroduces_the_bug(mad_floor, expected_kept):
    """The regression's own witness. Three tied 2,000 nM values drag the group MAD down
    to 0.02 log units, and with the floor off that is enough to delete a 1,400 nM
    replicate sitting 0.16 log units (1.4x) from its own median."""
    sub = with_values(rows('HDAC1', 'IC50', [2000.0, 2000.0, 2000.0, 1900.0, 2100.0,
                                             1850.0, 1400.0]))
    kept = dp.apply_outlier_removal(sub, 'HDAC1', 'IC50', mad_floor=mad_floor)
    assert len(kept) == expected_kept


# --------------------------------------------------------------------------
# The filters inside aggregate()
# --------------------------------------------------------------------------
def test_aggregate_applies_both_filters_before_the_weighted_mean():
    frame = pd.concat([
        rows('HDAC8', 'IC50', [100.0, 110.0, 90.0, 105.0, 95.0, 0.001, 5_000_000.0]),
    ], ignore_index=True)
    ceiling_log, outlier_log = [], []
    agg = dp.aggregate(frame, 'HDAC8', 'IC50', 'pIC50',
                       ceiling_log=ceiling_log, outlier_log=outlier_log)
    assert ceiling_log[0]['rows_removed'] == 1     # 5,000,000 nM
    assert outlier_log[0]['rows_removed'] == 1     # 0.001 nM
    assert agg['n_measurements'].iloc[0] == 5
    assert agg['pIC50'].iloc[0] == pytest.approx(9 - np.log10(100), abs=0.05)


def test_filters_are_taken_from_one_dict_so_settings_cannot_diverge():
    frame = rows('HDAC8', 'IC50', [100.0, 110.0, 90.0, 105.0, 95.0, 0.001])
    off = dict(dp.DEFAULT_FILTERS, outlier_min_n=1_000_000)
    outlier_log = []
    dp.aggregate(frame, 'HDAC8', 'IC50', 'pIC50', outlier_log=outlier_log, filters=off)
    assert outlier_log == []


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
def report_for(filters, ceiling_log=(), outlier_log=()):
    empty = {fn: pd.DataFrame(columns=['canonical_smiles', vc, 'n_measurements'])
             for fn, _, _, vc in dp.OUTPUTS}
    return dp.format_report([], pd.DataFrame(), [], empty, [], exclusions=(),
                            ceiling_log=ceiling_log, outlier_log=outlier_log,
                            filters=filters)


def test_the_report_describes_the_settings_the_run_actually_used():
    """The report used to interpolate the module defaults, so a run with overridden
    thresholds documented itself with numbers it had not used."""
    filters = dict(dp.DEFAULT_FILTERS, affinity_ceiling_nm=50_000, outlier_min_n=10,
                   outlier_z_threshold=2.0, outlier_mad_floor=0.25)
    text = report_for(
        filters,
        ceiling_log=[{'target': 'HDAC1', 'activity_type': 'IC50', 'ceiling_nm': 50_000,
                      'rows_removed': 7, 'compounds_removed': 3,
                      'max_value_removed': 9e6}],
        outlier_log=[{'target': 'HDAC1', 'activity_type': 'IC50', 'min_n': 10,
                      'z_threshold': 2.0, 'mad_floor': 0.25,
                      'groups': [{'canonical_smiles': 'CCO', 'n': 10, 'n_removed': 1}],
                      'rows_removed': 1, 'compounds_affected': 1,
                      'min_deviation_removed': 1.2, 'max_deviation_removed': 1.2}])
    assert 'above 50,000 nM' in text
    assert 'at least 10 duplicate measurements' in text
    assert '> 2.0' in text
    assert 'floored at 0.25 log units' in text
    assert str(dp.DEFAULT_OUTLIER_Z_THRESHOLD) not in text.split('## Per-compound')[1]


def test_the_empty_case_also_reports_the_settings_the_run_used():
    filters = dict(dp.DEFAULT_FILTERS, affinity_ceiling_nm=50_000, outlier_min_n=10)
    text = report_for(filters)
    assert '50,000 nM ceiling' in text
    assert 'at least 10 duplicate measurements' in text
