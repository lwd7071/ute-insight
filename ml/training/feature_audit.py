"""Independent audit of fitted feature bundles, including metadata scaling."""
import numpy as np
from scipy import sparse
from ml.preprocessing.feature_pipeline import META, metadata, vectorizers
from ml.training.data import require
from ml.training.baseline_a import sha_ids


FEATURE_ORDER = ("bow", "tfidf_word", "tfidf_char", "tfidf_hybrid", "tfidf_meta")


def audit_feature_bundle(prepared, fit, held, *, feature_id, variant="basic", context=False):
    require(feature_id in FEATURE_ORDER, "Unknown feature type")
    tr = prepared["transformer"]
    require((tr.feature_id,tr.variant,tr.context)==(feature_id,variant,context), "Unexpected transformer settings")
    field = "text_basic" if variant == "basic" else "text_clean"
    names = ("tfidf_word", "tfidf_char") if feature_id in ("tfidf_hybrid", "tfidf_meta") else (feature_id,)
    expected_blocks = [(f,n) for f in [field]+([f"post_{field}"] if context else []) for n in names]
    require(len(tr.blocks)==len(expected_blocks), "Unexpected feature block count")
    train_blocks, held_blocks, dimensions = [], [], []
    for (actual_field, vec), (expected_field, name) in zip(tr.blocks, expected_blocks):
        require(actual_field==expected_field, "Non-allowlisted feature input field")
        ref = vectorizers()[name]
        require(type(vec) is type(ref) and vec.get_params()==ref.get_params(), "Vectorizer config mismatch")
        ref.fit([r[expected_field] for r in fit])
        require(vec.vocabulary_==ref.vocabulary_, "Vocabulary differs from Train-only refit")
        train = ref.transform([r[expected_field] for r in fit]).tocsr()
        held_matrix = ref.transform([r[expected_field] for r in held]).tocsr()
        if name != "bow":
            np.testing.assert_allclose(vec.idf_, ref.idf_)
            np.testing.assert_allclose(vec.idf_, np.log((1+len(fit))/(1+np.asarray(train.getnnz(axis=0))))+1)
        train_blocks.append(train); held_blocks.append(held_matrix)
        dimensions.append({"field":expected_field,"block":name,"dimension":train.shape[1],"vocabulary_train_only":True,"idf_train_only":name!="bow"})
    if feature_id == "tfidf_meta":
        require(tr.scaler is not None, "Missing metadata scaler")
        raw_train = metadata(fit,variant); raw_held = metadata(held,variant)
        max_abs = raw_train.max(axis=0).toarray().ravel()
        scales = np.where(max_abs==0,1,max_abs)
        np.testing.assert_allclose(tr.scaler.max_abs_,max_abs)
        np.testing.assert_allclose(tr.scaler.scale_,scales)
        require(tr.scaler.n_samples_seen_==len(fit),"Scaler fit count mismatch")
        train_blocks.append(raw_train.multiply(1/scales).tocsr()); held_blocks.append(raw_held.multiply(1/scales).tocsr())
        dimensions.append({"field":"metadata_allowlist","block":"max_abs","dimension":len(META),"scaler_train_only":True})
    else:
        require(tr.scaler is None,"Unexpected metadata scaler")
    for key, expected in (("X_train",train_blocks),("X_held",held_blocks)):
        actual = prepared[key]
        target = sparse.hstack(expected,format="csr")
        require(sparse.isspmatrix_csr(actual) and actual.shape==target.shape and np.isfinite(actual.data).all() and (actual.data>=0).all(),"Invalid matrix")
        np.testing.assert_allclose((actual-target).data,0,atol=1e-12)
    require(all(r["split"]=="train" for r in fit) and all(r["split"] in ("validation","cv_validation") for r in held),"Invalid split")
    require(not ({r["entity_id"] for r in fit}&{r["entity_id"] for r in held}),"Entity overlap")
    require(not ({r["post_id"] for r in fit}&{r["post_id"] for r in held}),"Post overlap")
    require(not ({r["split_group_id"] for r in fit}&{r["split_group_id"] for r in held}),"Group overlap")
    return {"status":"pass","feature_id":feature_id,"train_count":len(fit),"held_count":len(held),"train_ids_sha256":sha_ids(fit),"held_ids_sha256":sha_ids(held),"blocks":dimensions,"feature_dimension":prepared["X_train"].shape[1],"matrix_refit_match":True,"heldout_fit_count":0,"post_group_overlap":0}
