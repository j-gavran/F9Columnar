import awkward as ak
import numpy as np
from numba import njit


def _ak_num(arrays):
    try:
        return ak.num(arrays, axis=1)
    except Exception as e:
        return ak.num(arrays, axis=0)  # is already flat


def count_event_objects(arrays):
    counts = dict()

    if len(arrays.fields) == 0:
        return _ak_num(arrays)

    for f in arrays.fields:
        counts[f] = _ak_num(arrays[f])

    return counts


def ak_replace(array, replace_dct):
    """https://stackoverflow.com/questions/65729150/efficient-method-to-replace-values-in-awkward-array-according-to-a-dictionary"""
    flattened, num = ak.flatten(array), ak.num(array)

    keys = ak.Array(replace_dct.keys())
    values = ak.Array([replace_dct[key] for key in keys])

    lookup_index = np.searchsorted(np.asarray(keys), np.asarray(flattened), side="left")

    return ak.unflatten(values[keys[lookup_index]], num)


@njit
def make_mask_empty(array):
    mask = np.empty(len(array), np.bool_)

    for i, list_of_records in enumerate(array):
        if len(list_of_records) == 0:
            mask[i] = False
        else:
            mask[i] = True

    return mask


def ak_fill_empty(array, fill_value=None):
    mask = make_mask_empty(array)
    array = array.mask[mask]

    if fill_value is not None:
        array = ak.fill_none(array, fill_value, axis=0)

    return array


def ak_abs(array):
    return abs(array)


def ak_dr(eta, phi):
    eta_flat, phi_flat = ak.flatten(eta), ak.flatten(phi)
    eta_diff2, phi_diff2 = (eta_flat[0::2] - eta_flat[1::2]) ** 2, (phi_flat[0::2] - phi_flat[1::2]) ** 2
    return (eta_diff2 + phi_diff2) ** 0.5


def ak_sum(array):
    return ak.sum(array, axis=1)


def ak_leading(array):
    return ak.fill_none(ak.max(array, axis=1), 0.0)


def ak_subleading(array):
    return ak.fill_none(ak.sort(array, axis=1, ascending=False)[:, 1], 0.0)


def ak_charges(array, charges_lst):
    """Get mask for charges.

    Parameters
    ----------
    array : ak.Array
        Input jagged event array of charges. Inner arrays should have the same length.
    charges_lst : list of lists
        List of lists of charges to match. Example: [[1, 1], [-1, -1]].

    Returns
    -------
    ak.Array
        Mask for given charges.
    """
    all_charge_masks = []
    for charge_lst in charges_lst:
        masks = []
        for i, charge in enumerate(charge_lst):
            mask = array[:, i] == charge
            masks.append(mask)

        charge_mask = masks.pop(0)
        for mask in masks:
            charge_mask = charge_mask & mask

        all_charge_masks.append(charge_mask)

    combined_charge_mask = all_charge_masks.pop(0)
    for charge_mask in all_charge_masks:
        combined_charge_mask = combined_charge_mask | charge_mask

    return combined_charge_mask
