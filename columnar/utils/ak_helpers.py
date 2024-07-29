import awkward as ak
import numpy as np
import vector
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


def ak_sum(array):
    return ak.sum(array, axis=1)


def ak_leading(array):
    return ak.fill_none(ak.max(array, axis=1), 0.0)


def ak_subleading(array):
    return ak.fill_none(ak.sort(array, axis=1, ascending=False)[:, 1], 0.0)


def ak_dr(eta, phi):
    mask_eta, mask_phi = ak.num(eta) >= 2, ak.num(phi) >= 2
    mask = mask_eta & mask_phi

    eta, phi = eta[mask], phi[mask]

    eta_leading, eta_subleading = ak_leading(eta), ak_subleading(eta)
    phi_leading, phi_subleading = ak_leading(phi), ak_subleading(phi)

    dR = ((eta_leading - eta_subleading) ** 2 + (phi_leading - phi_subleading) ** 2) ** 0.5

    return dR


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


@njit
def _get_unique(ak_arr_builder, ak_arr):
    for sub_arr in ak_arr:
        unique = np.unique(np.asarray(sub_arr))

        ak_arr_builder.begin_list()
        for u in unique:
            ak_arr_builder.append(u)
        ak_arr_builder.end_list()

    return ak_arr_builder


def ak_unique(ak_arr):
    ak_arr = ak.fill_none(ak_arr, [])

    builder = ak.ArrayBuilder()
    _get_unique(builder, ak_arr)

    array = builder.snapshot()
    return array


@njit
def _add_vectors(array):
    """This is a fix because ak.sum(v, axis=1).tau is not working as expected in vector==0.8.5 from LCG.

    References
    ----------
    [1] - https://github.com/scikit-hep/awkward/issues/1375
    [2] - https://github.com/scikit-hep/awkward/issues/824

    """
    output_pt = np.empty(len(array))
    output_eta = np.empty(len(array))
    output_phi = np.empty(len(array))
    output_m = np.empty(len(array))

    for index, single_list in enumerate(array):
        sum_of_vectors = vector.obj(pt=0.0, eta=0.0, phi=0.0, m=0.0)

        for input_vector in single_list:
            sum_of_vectors = sum_of_vectors + input_vector

        output_pt[index] = sum_of_vectors.pt
        output_eta[index] = sum_of_vectors.eta
        output_phi[index] = sum_of_vectors.phi
        output_m[index] = sum_of_vectors.mass

    return output_pt, output_eta, output_phi, output_m


def ak_inv_mass(pt, eta, phi, m_value, return_zip=False):
    if True in ak.num(pt) <= 1:
        raise ValueError("At least one event has less than 2 particles.")

    v = vector.zip(
        {
            "pt": pt,
            "eta": eta,
            "phi": phi,
            "m": ak.full_like(pt, m_value),
        },
    )

    output_pt, output_eta, output_phi, output_m = _add_vectors(v)

    if return_zip:
        return ak.zip(
            {
                "pt": output_pt,
                "eta": output_eta,
                "phi": output_phi,
                "m": output_m,
            },
            with_name="Momentum4D",
        )
    else:
        return output_m
