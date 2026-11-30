"""Native TVM slices for exact E4B query tiling without dropping tokens."""

from tvm import relax, te, tirx


def build_query(width):
    if width not in (256, 512):
        raise ValueError("Unexpected E4B attention width")
    full = tirx.Var("full", "int64")
    count = tirx.Var("count", "int64")
    query = relax.Var("query", relax.TensorType((1, 8, full, width), "float32"))
    start = relax.Var("start", relax.TensorType((1,), "int32"))
    template = relax.Var("template", relax.TensorType((1, count), "float32"))
    builder = relax.BlockBuilder()

    def sliced(source, offset, selected):
        return te.compute(
            (1, 8, selected.shape[1], width),
            lambda batch, head, token, channel: source[
                batch, head, offset[0] + token, channel
            ],
            name="query_tile",
        )

    with builder.function("main", [query, start, template]):
        with builder.dataflow():
            value = builder.emit_te(sliced, query, start, template)
            output = builder.emit_output(value)
        builder.emit_func_output(output)
    return builder.get()


def build_rows(width):
    if width not in (256, 2560):
        raise ValueError("Unexpected E4B input width")
    full = tirx.Var("full", "int64")
    count = tirx.Var("count", "int64")
    values = relax.Var("values", relax.TensorType((1, full, width), "float32"))
    start = relax.Var("start", relax.TensorType((1,), "int32"))
    template = relax.Var("template", relax.TensorType((1, count), "float32"))
    builder = relax.BlockBuilder()

    def sliced(source, offset, selected):
        return te.compute(
            (1, selected.shape[1], width),
            lambda batch, token, channel: source[batch, offset[0] + token, channel],
            name="row_tile",
        )

    with builder.function("main", [values, start, template]):
        with builder.dataflow():
            value = builder.emit_te(sliced, values, start, template)
            output = builder.emit_output(value)
        builder.emit_func_output(output)
    return builder.get()


def build_concat():
    left_length = tirx.Var("left_length", "int64")
    right_length = tirx.Var("right_length", "int64")
    left = relax.Var("left", relax.TensorType((1, left_length, 2560), "float32"))
    right = relax.Var("right", relax.TensorType((1, right_length, 2560), "float32"))
    builder = relax.BlockBuilder()
    with builder.function("main", [left, right]):
        with builder.dataflow():
            output = builder.emit_output(relax.op.concat((left, right), axis=1))
        builder.emit_func_output(output)
    return builder.get()


def build_kv_concat(width):
    if width not in (256, 512):
        raise ValueError("Unexpected E4B attention width")
    prefix_length = tirx.Var("prefix_length", "int64")
    suffix_length = tirx.Var("suffix_length", "int64")
    prefix = relax.Var(
        "prefix", relax.TensorType((1, 2, prefix_length, width), "float32")
    )
    suffix = relax.Var(
        "suffix", relax.TensorType((1, 2, suffix_length, width), "float32")
    )
    builder = relax.BlockBuilder()
    with builder.function("main", [prefix, suffix]):
        with builder.dataflow():
            output = builder.emit_output(relax.op.concat((prefix, suffix), axis=2))
        builder.emit_func_output(output)
    return builder.get()
