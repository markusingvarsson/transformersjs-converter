from optimum.exporters.onnx import main_export
from onnxruntime.quantization.onnx_quantizer import ONNXQuantizer
from onnxruntime.quantization import QuantizationMode, QuantType
from onnxruntime.quantization.registry import IntegerOpsRegistry
from transformers import AutoConfig, GenerationConfig
from pathlib import Path
import onnx

ALIGNMENT_HEADS_MAPPING = {
"whisper-tiny.en": [[1, 0], [2, 0], [2, 5], [3, 0], [3, 1], [3, 2], [3, 3], [3, 4]],
"whisper-tiny": [[2, 2], [3, 0], [3, 2], [3, 3], [3, 4], [3, 5]],
"whisper-base.en": [[3, 1], [4, 2], [4, 3], [4, 7], [5, 1]],
"whisper-base": [[3, 3], [4, 7], [5, 1], [5, 2], [5, 4], [5, 6], [5, 7], [6, 1]],
"whisper-small.en": [[10, 0], [10, 1], [10, 2], [10, 3], [10, 6], [10, 7], [10, 8], [10, 9], [10, 10], [10, 11], [10, 12], [10, 13], [11, 2], [11, 4], [11, 6], [11, 7],
[11, 8], [11, 10], [11, 11]],
"whisper-small": [[5, 3], [5, 9], [8, 0], [8, 4], [8, 7], [8, 8], [9, 0], [9, 7], [9, 9], [10, 5]],
"whisper-medium.en": [[13, 15], [15, 4], [15, 15], [16, 1], [20, 0], [23, 4]],
"whisper-medium": [[13, 15], [15, 4], [15, 15], [16, 1], [20, 0], [23, 4]],
}

# Operators that need QUInt8 weights for browser compatibility
QUINT8_OPS = (
    "Conv",
    "GroupQueryAttention",
    "MultiHeadAttention",
)


def convert_to_onnx(
    model_path: Path, 
    output_dir: str, 
    task: str = "automatic-speech-recognition", 
    quantize: bool = True
    ) -> Path:
    """
    Convert HuggingFace model to ONNX format
    """
    main_export(model_path, output_dir, task, library_name="transformers")
    if quantize:
        quantize_onnx_models(output_dir)
    reorganize_files(output_dir)
    update_whisper_config(model_path, output_dir)
    return Path(output_dir)


def quantize_onnx_models(output_dir: str) -> None:
    output_path = Path(output_dir)
    onnx_files = list(output_path.glob("*.onnx"))
    for file in onnx_files:
        print(f"Quantizing {file.name}")

        model = onnx.load(str(file))
        op_types = get_operators(model)
        weight_type = (
            QuantType.QUInt8
            if any(op in QUINT8_OPS for op in op_types)
            else QuantType.QInt8
        )
        print(f"  Operators: {op_types}")
        print(f"  Using weight type: {'QUInt8' if weight_type == QuantType.QUInt8 else 'QInt8'}")

        quantizer = ONNXQuantizer(
            model,
            per_channel=None,
            reduce_range=None,
            mode=QuantizationMode.IntegerOps,
            static=False,
            weight_qType=weight_type,
            activation_qType=QuantType.QUInt8,
            tensors_range=None,
            nodes_to_quantize=[],
            nodes_to_exclude=[],
            op_types_to_quantize=list(IntegerOpsRegistry.keys()),
            extra_options=dict(
                EnableSubgraph=True,
                MatMulConstBOnly=True,
            ),
        )

        quantizer.quantize_model()
        onnx.save(quantizer.model.model, str(file))
        print(f"✓ Quantized {file.name}")
    
def reorganize_files(output_dir: str) -> None:
    output_path = Path(output_dir)
    onnx_subfolder = output_path / "onnx"
    onnx_subfolder.mkdir(exist_ok=True)

    files = list(output_path.glob("*.onnx"))
    print(f"Moving {len(files)} ONNX files to onnx/ subfolder...")
    for file in files:
        # Add _quantized suffix for transformers.js compatibility
        new_name = file.stem + "_quantized.onnx"
        new_location = onnx_subfolder / new_name
        file.rename(new_location)
        print(f"  {file.name} → {new_name}")

def get_alignment_heads(config):
    model_name = getattr(config, "_name_or_path", None)
    if not model_name:
        print("Warning: Could not determine model name")
        return None
    print(f"Looking for alignment heads for: {model_name}")

    for key, heads in ALIGNMENT_HEADS_MAPPING.items():
        if key in model_name:
            print("Found alignment heads")
            return heads
    
    print("Warning: Alignment heads not found")
    return None


def update_whisper_config(model_path: Path, output_dir: str) -> None:
    print("Updating Whisper Config")
    config = AutoConfig.from_pretrained(str(model_path))
    if config.model_type != 'whisper':
        print("Not a whisper model, skipping config update")
        return
    generation_config = GenerationConfig.from_pretrained(output_dir)
    alignment_heads = get_alignment_heads(config)
    if alignment_heads:
        generation_config.alignment_heads = alignment_heads
        print(f"Added {len(alignment_heads)} alignment heads")
    else:
        print("No alignment heads added (model not in mapping)")
    
    generation_config.save_pretrained(output_dir)


def get_operators(model: onnx.ModelProto) -> set:
    """Extract all operator types from the ONNX model graph."""
    operators = set()

    def traverse_graph(graph):
        for node in graph.node:
            operators.add(node.op_type)
            # Check subgraphs too
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    traverse_graph(attr.g)

    traverse_graph(model.graph)
    return operators
