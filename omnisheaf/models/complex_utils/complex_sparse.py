# Modified by the OmniSheaf authors from the DSHN code
# (https://github.com/EmaMule/DirectionalSheafHypergraphs, Apache License 2.0); see NOTICE.
import torch
import torch_sparse

def cspspmm(idx1, val1, idx2, val2, m, k, n, light = False):
    dtype = torch.result_type(val1, val2)
    val1 = val1.to(dtype)
    val2 = val2.to(dtype)

    if light:
        return torch_sparse.spspmm(idx1, val1, idx2, val2, m, k, n) # does not propagate gradients
    
    else:
        # for now I'm not sure we can do better then this

        # Build coalesced complex-dtype sparse tensors
        A = torch.sparse_coo_tensor(idx1, val1, (m, k)).coalesce()
        B = torch.sparse_coo_tensor(idx2, val2, (k, n)).coalesce()

        # complex sparse product
        C = torch.sparse.mm(A, B).coalesce()
        return C.indices(), C.values()

# Complex sparse-dense multiply
def cs_spmm(idx, val, m, n, x):
    # promote val to complex if needed
    dtype = torch.result_type(val, x)
    val = val.to(dtype)
    x = x.to(dtype)

    
    # we assume the input X to be always complex

    # build a single complex sparse matrix
    A = torch.sparse_coo_tensor(idx, val, (m, n)).coalesce()

    # use torch.sparse.mm, which DOES propagate grad to A.values()
    Y = torch.sparse.mm(A, x)
    return Y

def spspmm(idx1, val1, idx2, val2, m, k, n, light = False):

    if light:
        return torch_sparse.spspmm(idx1, val1, idx2, val2, m, k, n) # does not propagate gradients (as Iulia)
    else:
        # Build coalesced complex-dtype sparse tensors
        A = torch.sparse_coo_tensor(idx1, val1, (m, k)).coalesce()
        B = torch.sparse_coo_tensor(idx2, val2, (k, n)).coalesce()

        # complex sparse product
        C = torch.sparse.mm(A, B).coalesce()
        return C.indices(), C.values()


def spmm(idx, val, m, n, x):

    A = torch.sparse_coo_tensor(idx, val, (m, n)).coalesce()
    Y = torch.sparse.mm(A, x)
    return Y