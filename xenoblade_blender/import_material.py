import typing

import bpy

from xenoblade_blender.node_group import *
from xenoblade_blender.node_layout import layout_nodes

if typing.TYPE_CHECKING:
    from xc3_model_py import xc3_model_py
else:
    from . import xc3_model_py


class ImportMaterialException(Exception):
    pass


def import_material(
    name: str,
    material: xc3_model_py.material.Material,
    models: xc3_model_py.Models,
    blender_images: list[bpy.types.Image],
    shader_images: dict[str, bpy.types.Image],
    image_textures,
    samplers,
) -> bpy.types.Material:
    blender_material = bpy.data.materials.new(name)

    # Add some custom properties to make debugging easier.
    blender_material["technique_index"] = material.techniques[-1].technique_index

    blender_material.use_nodes = True
    nodes = blender_material.node_tree.nodes
    links = blender_material.node_tree.links

    # Create the nodes from scratch to ensure the required nodes are present.
    # This avoids hard coding names like "Material Output" that depend on the UI language.
    nodes.clear()

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")

    output_node = nodes.new("ShaderNodeOutputMaterial")

    links.new(bsdf.outputs["BSDF"], output_node.inputs["Surface"])

    # Get information on how the decompiled shader code assigns outputs.
    # The G-Buffer output textures can be mapped to inputs on the principled BSDF.
    # Textures provide less accurate fallback assignments based on usage hints.
    output_assignments = material.output_assignments(models, image_textures, 0.0)
    mat_id = output_assignments.mat_id()

    textures = material_images_samplers(material, blender_images, samplers)
    for texture_name, image in shader_images.items():
        textures[texture_name] = (image, None)

    parameters = material.parameters(
        models.material_animations, models.unks1_2_3, models.techniques, 0.0
    )

    # Create nodes for each unique assignment.
    # Storing the output name allows using a single node for values with multiple channels.
    used_expr_indices, used_expr_xyz_indices = used_assignments(output_assignments)
    assignment_outputs = []
    for i, expr in enumerate(output_assignments.exprs):
        if i in used_expr_indices:
            node_output = assign_output(
                expr,
                assignment_outputs,
                nodes,
                links,
                textures,
                parameters,
                output_assignments.exprs,
            )
            assignment_outputs.append(node_output)
        else:
            assignment_outputs.append(None)

    assignment_outputs_xyz = []
    for i, expr_xyz in enumerate(output_assignments.exprs_xyz):
        if i in used_expr_xyz_indices:
            node_output = assign_output_xyz(
                expr_xyz,
                assignment_outputs,
                assignment_outputs_xyz,
                nodes,
                links,
                textures,
                parameters,
                output_assignments.exprs,
            )
            assignment_outputs_xyz.append(node_output)
        else:
            assignment_outputs_xyz.append(None)

    gbuffer = create_node_group(nodes, "G-buffer", gbuffer_node_group)

    # Skip unused outputs like velocity.
    for i in [0, 1, 2, 5]:
        output_assignment = output_assignments.output_assignments[i]
        if output_assignment.xyz is not None:
            assign_index(
                output_assignment.xyz,
                assignment_outputs_xyz,
                links,
                gbuffer.inputs[f"Output{i}.rgb"],
            )
        else:
            if (
                output_assignment.x is not None
                or output_assignment.y is not None
                or output_assignment.z is not None
            ):
                node = nodes.new("ShaderNodeCombineXYZ")
                assign_index(
                    output_assignment.x,
                    assignment_outputs,
                    links,
                    node.inputs["X"],
                )
                assign_index(
                    output_assignment.y,
                    assignment_outputs,
                    links,
                    node.inputs["Y"],
                )
                assign_index(
                    output_assignment.z,
                    assignment_outputs,
                    links,
                    node.inputs["Z"],
                )
                links.new(node.outputs["Vector"], gbuffer.inputs[f"Output{i}.rgb"])

        assign_index(
            output_assignment.w,
            assignment_outputs,
            links,
            gbuffer.inputs[f"Output{i}.a"],
        )

    has_alpha = material.state_flags.blend_mode not in [
        xc3_model_py.material.BlendMode.Disabled,
        xc3_model_py.material.BlendMode.Disabled2,
    ]

    if has_alpha and output_assignments.output_assignments[0].w is not None:
        links.new(gbuffer.outputs["Output0.a"], bsdf.inputs["Alpha"])

    mix_ao = nodes.new("ShaderNodeMix")
    mix_ao.label = "Ambient Occlusion"
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.inputs["B"].default_value = (1.0, 1.0, 1.0, 1.0)
    mix_ao.inputs["Factor"].default_value = 1.0

    # RGB base color.
    links.new(gbuffer.outputs["Output0.rgb"], mix_ao.inputs["A"])

    o2_xyz = nodes.new("ShaderNodeSeparateXYZ")
    links.new(gbuffer.outputs["Output2.rgb"], o2_xyz.inputs["Vector"])

    # Single channel ambient occlusion.
    if output_assignments.output_assignments[2].z is not None:
        links.new(o2_xyz.outputs["Z"], mix_ao.inputs["B"])

    normal_map = assign_normal_map(
        nodes,
        links,
        bsdf,
        output_assignments.output_assignments[2].x,
        output_assignments.output_assignments[2].y,
        o2_xyz,
    )

    if (
        output_assignments.output_assignments[2].x is None
        and output_assignments.output_assignments[2].y is None
        and output_assignments.output_assignments[2].z is None
    ):
        nodes.remove(o2_xyz)

    if (
        output_assignments.output_assignments[1].x is not None
        or output_assignments.output_assignments[1].y is not None
    ):
        o1_xyz = nodes.new("ShaderNodeSeparateXYZ")
        links.new(gbuffer.outputs["Output1.rgb"], o1_xyz.inputs["Vector"])

        if output_assignments.output_assignments[1].x is not None:
            links.new(o1_xyz.outputs["X"], bsdf.inputs["Metallic"])

        # Invert glossiness to get roughness.
        invert = nodes.new("ShaderNodeMath")
        invert.operation = "SUBTRACT"
        invert.inputs[0].default_value = 1.0
        if output_assignments.output_assignments[1].y is not None:
            links.new(o1_xyz.outputs["Y"], invert.inputs[1])

        links.new(invert.outputs["Value"], bsdf.inputs["Roughness"])

    if (
        output_assignments.output_assignments[5].x is not None
        or output_assignments.output_assignments[5].y is not None
        or output_assignments.output_assignments[5].z is not None
    ):
        # TODO: Toon and hair shaders always use specular color?
        # Xenoblade X models typically use specular but don't have a mat id value yet.
        # TODO: use the material render flags instead for better accuracy.
        if mat_id in [2, 5] or mat_id is None:
            links.new(gbuffer.outputs["Output5.rgb"], bsdf.inputs["Specular Tint"])
        else:
            links.new(gbuffer.outputs["Output5.rgb"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = 1.0

    final_albedo = mix_ao

    # Toon and hair materials use toon gradient ramps.
    if mat_id in [2, 5]:
        texture_node = nodes.new("ShaderNodeTexImage")
        texture_node.label = "gTToonGrad"
        if "gTToonGrad" in shader_images:
            texture_node.image = shader_images["gTToonGrad"]

        # HACK: Fix a faceted appearance from the layer weight facing ratio.
        texture_node.interpolation = "Closest"

        uvs = create_node_group(nodes, "ToonGradUVs", toon_grad_uvs_node_group)
        links.new(uvs.outputs["Vector"], texture_node.inputs["Vector"])

        if normal_map is not None:
            links.new(normal_map.outputs["Normal"], uvs.inputs["Normal"])

        row_index = nodes.new("ShaderNodeValue")
        row_index.label = "Toon Gradient Row"
        links.new(row_index.outputs["Value"], uvs.inputs["Row Index"])

        # Try and find the non processed value.
        # This works since type 26 only seems to be used for toon gradients.
        for c in material.work_callbacks:
            if c.callback_type == xc3_model_py.material.WorkCallbackType.ToonId:
                row_index.outputs[0].default_value = material.work_values[c.value + 1]
                break

        # Approximate the lighting ramp by multiplying base color.
        # This preserves compatibility with Cycles.
        mix_ramp = nodes.new("ShaderNodeMix")
        mix_ramp.label = "Toon Lighting"
        mix_ramp.data_type = "RGBA"
        mix_ramp.blend_type = "MULTIPLY"
        mix_ramp.inputs["Factor"].default_value = 1.0
        links.new(mix_ao.outputs["Result"], mix_ramp.inputs["A"])
        links.new(texture_node.outputs["Color"], mix_ramp.inputs["B"])

        if texture_node.image is not None:
            # Don't connect the toon nodes if the gradient texture is missing.
            # This avoids black material rendering.
            final_albedo = mix_ramp

    # In game textures use _UNORM formats and write to a non sRGB texture.
    # The deferred lighting shaders for all games use gamma 2.2 instead of sRGB.
    base_color = nodes.new("ShaderNodeGamma")
    links.new(final_albedo.outputs["Result"], base_color.inputs["Color"])
    base_color.inputs["Gamma"].default_value = 2.2

    # TODO: Improve node layout when not using the bsdf node.
    # TODO: Multiply inverted?
    match material.state_flags.blend_mode:
        case xc3_model_py.material.BlendMode.Multiply:
            # Use a workaround for multiply blending compatible with Cycles.
            transparent_bsdf = nodes.new("ShaderNodeBsdfTransparent")
            links.new(base_color.outputs["Color"], transparent_bsdf.inputs["Color"])
            links.new(transparent_bsdf.outputs["BSDF"], output_node.inputs["Surface"])
        case xc3_model_py.material.BlendMode.Add | xc3_model_py.material.BlendMode.Unk2:
            # Use a workaround for additive blending compatible with Cycles.
            # TODO: Multiply by source alpha for BlendMode.Unk2
            links.new(base_color.outputs["Color"], bsdf.inputs["Base Color"])

            transparent_bsdf = nodes.new("ShaderNodeBsdfTransparent")
            links.new(transparent_bsdf.outputs["BSDF"], output_node.inputs["Surface"])

            add_shader = nodes.new("ShaderNodeAddShader")
            links.new(bsdf.outputs["BSDF"], add_shader.inputs[0])
            links.new(transparent_bsdf.outputs["BSDF"], add_shader.inputs[1])
            links.new(add_shader.outputs["Shader"], output_node.inputs["Surface"])
        case _:
            links.new(base_color.outputs["Color"], bsdf.inputs["Base Color"])

    if has_alpha:
        blender_material.blend_method = "BLEND"

    if material.alpha_test is not None:
        import_texture_alpha_test(
            material, blender_images, samplers, blender_material, nodes, links, bsdf
        )

    layout_nodes(output_node, links)

    return blender_material


def import_texture_alpha_test(
    material, blender_images, samplers, blender_material, nodes, links, bsdf
):
    texture = material.alpha_test
    name = "alpha_test_texture"
    channel = ["Red", "Green", "Blue", "Alpha"][material.alpha_texture_channel_index()]

    node = nodes.new("ShaderNodeTexImage")
    node.name = name
    node.label = "AlphaTest"

    try:
        node.image = blender_images[texture.image_texture_index]
    except IndexError:
        pass

    if texture.sampler_index < len(samplers):
        set_sampler(node, samplers[texture.sampler_index])

    if channel == "Alpha":
        links.new(node.outputs["Alpha"], bsdf.inputs["Alpha"])
    else:
        rgb_node = nodes.new("ShaderNodeSeparateColor")
        links.new(node.outputs["Color"], rgb_node.inputs["Color"])
        links.new(rgb_node.outputs[channel], bsdf.inputs["Alpha"])

    # TODO: Support alpha blending?
    blender_material.blend_method = "CLIP"


def material_images_samplers(material, blender_images, samplers):
    material_textures = {}

    # xc3_lib and xc3_model code currently hardcode the last technique.
    # Add an offset to select the appropriate texture list.
    # TODO: Update the name but not the label to avoid interfering with material texture edits?
    offset = 0
    if len(material.techniques) > 1:
        offset = material.techniques[0].material_texture_count
        if offset >= len(material.textures):
            # TODO: Does this only happen for xcxde?
            offset = 0

    for i, texture in enumerate(material.textures[offset:]):
        name = f"s{i}"

        image = None
        try:
            image = blender_images[texture.image_texture_index]
        except IndexError:
            pass

        # TODO: xenoblade x samplers?
        sampler = None
        if texture.sampler_index < len(samplers):
            sampler = samplers[texture.sampler_index]

        material_textures[name] = (image, sampler)

    return material_textures


def assign_normal_map(
    nodes,
    links,
    bsdf,
    x_assignment: int | None,
    y_assignment: int | None,
    output2_xyz: bpy.types.Node,
) -> bpy.types.Node | None:
    if x_assignment is None or y_assignment is None:
        return None

    # TODO: Move this to before assigning the gbuffer input?
    remap_x = nodes.new("ShaderNodeMath")
    remap_x.operation = "MULTIPLY_ADD"
    links.new(output2_xyz.outputs["X"], remap_x.inputs[0])
    remap_x.inputs[1].default_value = 0.5
    remap_x.inputs[2].default_value = 0.5

    remap_y = nodes.new("ShaderNodeMath")
    remap_y.operation = "MULTIPLY_ADD"
    links.new(output2_xyz.outputs["Y"], remap_y.inputs[0])
    remap_y.inputs[1].default_value = 0.5
    remap_y.inputs[2].default_value = 0.5

    normals = create_node_group(nodes, "NormalsXY", normals_xy_node_group)
    links.new(remap_x.outputs["Value"], normals.inputs["X"])
    links.new(remap_y.outputs["Value"], normals.inputs["Y"])

    links.new(normals.outputs["Normal"], bsdf.inputs["Normal"])

    return normals


def assign_output(
    assignment: xc3_model_py.shader_database.OutputExpr,
    assignment_outputs: list[tuple[bpy.types.Node, str] | None],
    nodes,
    links,
    textures: dict[str, tuple[bpy.types.Image | None, xc3_model_py.Sampler | None]],
    parameters: xc3_model_py.material.MaterialParameters,
    exprs: list[xc3_model_py.shader_database.OutputExpr],
) -> tuple[bpy.types.Node, str] | float | None:
    if func := assignment.func():
        return assign_func(func, assignment_outputs, nodes, links)
    elif value := assignment.value():
        return assign_value(
            value, assignment_outputs, nodes, links, textures, parameters, exprs
        )
    else:
        return None


def assign_func(
    func: xc3_model_py.shader_database.OutputExprFunc,
    assignment_outputs: list[tuple[bpy.types.Node, str] | None],
    nodes,
    links,
) -> tuple[bpy.types.Node, str] | None:
    def mix_rgba_node(ty):
        return assign_mix_rgba(
            func,
            assignment_outputs,
            nodes,
            links,
            ty,
        )

    def math_node(ty):
        return assign_math(
            func,
            assignment_outputs,
            nodes,
            links,
            ty,
        )

    def group_node(func, name, create_node_tree):
        return create_cached_func_group_node(nodes, func, name, create_node_tree)

    def assign_args(func, node, params):
        return assign_func_args(func, params, assignment_outputs, links, node)

    match func.op:
        case xc3_model_py.shader_database.Operation.Unk:
            return None
        case xc3_model_py.shader_database.Operation.Mix:
            return mix_rgba_node("MIX")
        case xc3_model_py.shader_database.Operation.Mul:
            return math_node("MULTIPLY")
        case xc3_model_py.shader_database.Operation.Div:
            return math_node("DIVIDE")
        case xc3_model_py.shader_database.Operation.Add:
            return math_node("ADD")
        case xc3_model_py.shader_database.Operation.Sub:
            return math_node("SUBTRACT")
        case xc3_model_py.shader_database.Operation.Fma:
            return math_node("MULTIPLY_ADD")
        case xc3_model_py.shader_database.Operation.MulRatio:
            node = nodes.new("ShaderNodeMix")
            node.data_type = "RGBA"
            node.blend_type = "MULTIPLY"
            node.name = func_name(func)
            assign_args(func, node, ["A", "B", "Factor"])
            return node, "Result"
        case xc3_model_py.shader_database.Operation.AddNormalX:
            # Reuse the node for other channels if possible.
            node = group_node(func, "AddNormals", add_normals_node_group)
            assign_args(func, node, ["A.x", "A.y", "B.x", "B.y", "Factor"])
            return node, "X"
        case xc3_model_py.shader_database.Operation.AddNormalY:
            # Reuse the node for other channels if possible.
            node = group_node(func, "AddNormals", add_normals_node_group)
            assign_args(func, node, ["A.x", "A.y", "B.x", "B.y", "Factor"])
            return node, "Y"
        case xc3_model_py.shader_database.Operation.Overlay:
            return mix_rgba_node("OVERLAY")
        case xc3_model_py.shader_database.Operation.Overlay2:
            return mix_rgba_node("OVERLAY")
        case xc3_model_py.shader_database.Operation.OverlayRatio:
            return mix_rgba_node("OVERLAY")
        case xc3_model_py.shader_database.Operation.Power:
            return math_node("POWER")
        case xc3_model_py.shader_database.Operation.Min:
            return math_node("MINIMUM")
        case xc3_model_py.shader_database.Operation.Max:
            return math_node("MAXIMUM")
        case xc3_model_py.shader_database.Operation.Clamp:
            node = nodes.new("ShaderNodeClamp")
            node.name = func_name(func)
            assign_args(func, node, ["Value", "Min", "Max"])
            return node, "Result"
        case xc3_model_py.shader_database.Operation.Abs:
            return math_node("ABSOLUTE")
        case xc3_model_py.shader_database.Operation.Fresnel:
            node = group_node(func, "FresnelBlend", fresnel_blend_node_group)
            # TODO: normals?
            assign_args(func, node, ["Value"])
            return node, "Value"
        case xc3_model_py.shader_database.Operation.Sqrt:
            return math_node("SQRT")
        case xc3_model_py.shader_database.Operation.TexMatrix:
            node = group_node(func, "TexMatrix", tex_matrix_node_group)
            assign_args(func, node, ["U", "V", "A", "B", "C", "D"])
            return node, "Value"
        case xc3_model_py.shader_database.Operation.TexParallaxX:
            node = group_node(func, "TexParallax", tex_parallax_node_group)
            assign_args(func, node, ["Value", "Factor"])
            return node, "Value"
        case xc3_model_py.shader_database.Operation.TexParallaxY:
            node = group_node(func, "TexParallax", tex_parallax_node_group)
            assign_args(func, node, ["Value", "Factor"])
            return node, "Value"
        case xc3_model_py.shader_database.Operation.ReflectX:
            # Reuse the node for other channels if possible.
            node = group_node(func, "ReflectXYZ", reflect_xyz_node_group)
            assign_args(func, node, ["A.x", "A.y", "A.z", "B.x", "B.y", "B.z"])
            return node, "X"
        case xc3_model_py.shader_database.Operation.ReflectY:
            # Reuse the node for other channels if possible.
            node = group_node(func, "ReflectXYZ", reflect_xyz_node_group)
            assign_args(func, node, ["A.x", "A.y", "A.z", "B.x", "B.y", "B.z"])
            return node, "Y"
        case xc3_model_py.shader_database.Operation.ReflectZ:
            # Reuse the node for other channels if possible.
            node = group_node(func, "ReflectXYZ", reflect_xyz_node_group)
            assign_args(func, node, ["A.x", "A.y", "A.z", "B.x", "B.y", "B.z"])
            return node, "Z"
        case xc3_model_py.shader_database.Operation.Floor:
            return math_node("FLOOR")
        case xc3_model_py.shader_database.Operation.Select:
            node = group_node(func, "Select", select_node_group)
            assign_args(func, node, ["Factor", "A", "B"])
            return node, "Value"
        case xc3_model_py.shader_database.Operation.Equal:
            node = group_node(func, "Equal", equal_node_group)
            assign_args(func, node, ["A", "B"])
            return node, "Value"
        case xc3_model_py.shader_database.Operation.NotEqual:
            node = group_node(func, "NotEqual", not_equal_node_group)
            assign_args(func, node, ["A", "B"])
            return node, "Value"
        case xc3_model_py.shader_database.Operation.Less:
            return math_node("LESS_THAN")
        case xc3_model_py.shader_database.Operation.Greater:
            return math_node("GREATER_THAN")
        case xc3_model_py.shader_database.Operation.LessEqual:
            # TODO: node group for leq?
            return math_node("LESS_THAN")
        case xc3_model_py.shader_database.Operation.GreaterEqual:
            # TODO: node group for geq?
            return math_node("GREATER_THAN")
        case xc3_model_py.shader_database.Operation.Dot4:
            node = group_node(func, "Dot4", dot4_node_group)
            assign_args(
                func, node, ["A.x", "A.y", "A.z", "A.w", "B.x", "B.y", "B.z", "B.w"]
            )
            return node, "Value"
        case xc3_model_py.shader_database.Operation.NormalMapX:
            # Reuse the node for other channels if possible.
            node = group_node(func, "NormalMapXYZ", normal_map_xyz_node_group)
            assign_args(func, node, ["X", "Y"])
            return node, "X"
        case xc3_model_py.shader_database.Operation.NormalMapY:
            # Reuse the node for other channels if possible.
            node = group_node(func, "NormalMapXYZ", normal_map_xyz_node_group)
            assign_args(func, node, ["X", "Y"])
            return node, "Y"
        case xc3_model_py.shader_database.Operation.NormalMapZ:
            # Reuse the node for other channels if possible.
            node = group_node(func, "NormalMapXYZ", normal_map_xyz_node_group)
            assign_args(func, node, ["X", "Y"])
            return node, "Z"
        case xc3_model_py.shader_database.Operation.NormalMapIntensityX:
            # Reuse the node for other channels if possible.
            node = group_node(func, "NormalMapXYZ", normal_map_xyz_node_group)
            assign_args(func, node, ["X", "Y", "Strength"])
            return node, "X"
        case xc3_model_py.shader_database.Operation.NormalMapIntensityY:
            # Reuse the node for other channels if possible.
            node = group_node(func, "NormalMapXYZ", normal_map_xyz_node_group)
            assign_args(func, node, ["X", "Y", "Strength"])
            return node, "Y"
        case xc3_model_py.shader_database.Operation.NormalMapIntensityZ:
            # Reuse the node for other channels if possible.
            node = group_node(func, "NormalMapXYZ", normal_map_xyz_node_group)
            assign_args(func, node, ["X", "Y", "Strength"])
            return node, "Z"
        case xc3_model_py.shader_database.Operation.MonochromeX:
            # Reuse the node for other channels if possible.
            node = group_node(func, "MonochromeXYZ", monochrome_xyz_node_group)
            assign_args(func, node, ["X", "Y", "Z", "Factor"])
            return node, "X"
        case xc3_model_py.shader_database.Operation.MonochromeY:
            # Reuse the node for other channels if possible.
            node = group_node(func, "MonochromeXYZ", monochrome_xyz_node_group)
            assign_args(func, node, ["X", "Y", "Z", "Factor"])
            return node, "Y"
        case xc3_model_py.shader_database.Operation.MonochromeZ:
            # Reuse the node for other channels if possible.
            node = group_node(func, "MonochromeXYZ", monochrome_xyz_node_group)
            assign_args(func, node, ["X", "Y", "Z", "Factor"])
            return node, "Z"
        case xc3_model_py.shader_database.Operation.Negate:
            node = nodes.new("ShaderNodeMath")
            node.name = func_name(func)
            node.operation = "MULTIPLY"

            assign_args(func, node, [0])
            node.inputs[1].default_value = -1.0

            return node, "Value"
        case xc3_model_py.shader_database.Operation.FurInstanceAlpha:
            node = nodes.new("ShaderNodeAttribute")
            node.name = func_name(func)
            node.attribute_name = "FurAlpha"
            return node, "Fac"
        # TODO: properly support type conversions or try and remove from database.
        case xc3_model_py.shader_database.Operation.Float:
            node = group_node(func, "Float", unary_passthrough_node_group)
            assign_args(func, node, ["Value"])
            return node, "Value"
        case xc3_model_py.shader_database.Operation.Int:
            node = group_node(func, "Int", unary_passthrough_node_group)
            assign_args(func, node, ["Value"])
            return node, "Value"
        case xc3_model_py.shader_database.Operation.Uint:
            node = group_node(func, "Uint", unary_passthrough_node_group)
            assign_args(func, node, ["Value"])
            return node, "Value"
        case xc3_model_py.shader_database.Operation.Truncate:
            return math_node("TRUNC")
        case xc3_model_py.shader_database.Operation.FloatBitsToInt:
            node = group_node(func, "FloatBitsToInt", unary_passthrough_node_group)
            assign_args(func, node, ["Value"])
            return node, "Value"
        case xc3_model_py.shader_database.Operation.IntBitsToFloat:
            node = group_node(func, "IntBitsToFloat", unary_passthrough_node_group)
            assign_args(func, node, ["Value"])
            return node, "Value"
        case xc3_model_py.shader_database.Operation.UintBitsToFloat:
            node = group_node(func, "UintBitsToFloat", unary_passthrough_node_group)
            assign_args(func, node, ["Value"])
            return node, "Value"
        case xc3_model_py.shader_database.Operation.InverseSqrt:
            return math_node("INVERSE_SQRT")
        case xc3_model_py.shader_database.Operation.Not:
            node = group_node(func, "Not", unary_passthrough_node_group)
            assign_args(func, node, ["Value"])
            return node, "Value"
        # TODO: can shifts and partial derivatives be calculated in Blender?
        case xc3_model_py.shader_database.Operation.LeftShift:
            node = group_node(func, "LeftShift", binary_passthrough_node_group)
            assign_args(func, node, ["A", "B"])
            return node, "Value"
        case xc3_model_py.shader_database.Operation.RightShift:
            node = group_node(func, "RightShift", binary_passthrough_node_group)
            assign_args(func, node, ["A", "B"])
            return node, "Value"
        case xc3_model_py.shader_database.Operation.PartialDerivativeX:
            node = group_node(func, "PartialDerivativeX", unary_passthrough_node_group)
            assign_args(func, node, ["Value"])
            return node, "Value"
        case xc3_model_py.shader_database.Operation.PartialDerivativeY:
            node = group_node(func, "PartialDerivativeY", unary_passthrough_node_group)
            assign_args(func, node, ["Value"])
            return node, "Value"
        case xc3_model_py.shader_database.Operation.Exp2:
            node = nodes.new("ShaderNodeMath")
            node.name = func_name(func)
            node.operation = "POWER"

            node.inputs[0].default_value = 2.0
            assign_args(func, node, [1])

            return node, "Value"
        case xc3_model_py.shader_database.Operation.Log2:
            node = nodes.new("ShaderNodeMath")
            node.name = func_name(func)
            node.operation = "LOGARITHM"

            assign_args(func, node, [0])
            node.inputs[1].default_value = 2.0

            return node, "Value"
        case xc3_model_py.shader_database.Operation.Sin:
            return math_node("SINE")
        case xc3_model_py.shader_database.Operation.Cos:
            return math_node("COSINE")
        case xc3_model_py.shader_database.Operation.NormalizeX:
            # Reuse the node for other channels if possible.
            node = group_node(func, "NormalizeXYZ", normalize_xyz_node_group)
            assign_args(func, node, ["X", "Y", "Z"])
            return node, "X"
        case xc3_model_py.shader_database.Operation.NormalizeY:
            # Reuse the node for other channels if possible.
            node = group_node(func, "NormalizeXYZ", normalize_xyz_node_group)
            assign_args(func, node, ["X", "Y", "Z"])
            return node, "Y"
        case xc3_model_py.shader_database.Operation.NormalizeZ:
            # Reuse the node for other channels if possible.
            node = group_node(func, "NormalizeXYZ", normalize_xyz_node_group)
            assign_args(func, node, ["X", "Y", "Z"])
            return node, "Z"
        case xc3_model_py.shader_database.Operation.MatMulPointProjX:
            # Reuse the node for other channels if possible.
            node = group_node(
                func, "MatMulPointProjXYZW", mat_mul_point_proj_xyzw_node_group
            )
            assign_args(func, node, ["X", "Y", "Z"])
            return node, "X"
        case xc3_model_py.shader_database.Operation.MatMulPointProjY:
            # Reuse the node for other channels if possible.
            node = group_node(
                func, "MatMulPointProjXYZW", mat_mul_point_proj_xyzw_node_group
            )
            assign_args(func, node, ["X", "Y", "Z"])
            return node, "Y"
        case xc3_model_py.shader_database.Operation.MatMulPointProjZ:
            # Reuse the node for other channels if possible.
            node = group_node(
                func, "MatMulPointProjXYZW", mat_mul_point_proj_xyzw_node_group
            )
            assign_args(func, node, ["X", "Y", "Z"])
            return node, "Z"
        case xc3_model_py.shader_database.Operation.MatMulPointProjW:
            # Reuse the node for other channels if possible.
            node = group_node(
                func, "MatMulPointProjXYZW", mat_mul_point_proj_xyzw_node_group
            )
            assign_args(func, node, ["X", "Y", "Z"])
            return node, "W"
        case xc3_model_py.shader_database.Operation.MatMulPointInstanceX:
            # Reuse the node for other channels if possible.
            node = group_node(
                func, "MatMulPointInstanceXYZ", mat_mul_point_instance_xyz_node_group
            )
            assign_args(func, node, ["X", "Y", "Z"])
            return node, "X"
        case xc3_model_py.shader_database.Operation.MatMulPointInstanceY:
            # Reuse the node for other channels if possible.
            node = group_node(
                func, "MatMulPointInstanceXYZ", mat_mul_point_instance_xyz_node_group
            )
            assign_args(func, node, ["X", "Y", "Z"])
            return node, "Y"
        case xc3_model_py.shader_database.Operation.MatMulPointInstanceZ:
            # Reuse the node for other channels if possible.
            node = group_node(
                func, "MatMulPointInstanceXYZ", mat_mul_point_instance_xyz_node_group
            )
            assign_args(func, node, ["X", "Y", "Z"])
            return node, "Z"
        case xc3_model_py.shader_database.Operation.MatMulVectorInstanceX:
            # Reuse the node for other channels if possible.
            node = group_node(
                func, "MatMulVectorInstanceXYZ", mat_mul_vector_instance_xyz_node_group
            )
            assign_args(func, node, ["X", "Y", "Z"])
            return node, "X"
        case xc3_model_py.shader_database.Operation.MatMulVectorInstanceY:
            # Reuse the node for other channels if possible.
            node = group_node(
                func, "MatMulVectorInstanceXYZ", mat_mul_vector_instance_xyz_node_group
            )
            assign_args(func, node, ["X", "Y", "Z"])
            return node, "Y"
        case xc3_model_py.shader_database.Operation.MatMulVectorInstanceZ:
            # Reuse the node for other channels if possible.
            node = group_node(
                func, "MatMulVectorInstanceXYZ", mat_mul_vector_instance_xyz_node_group
            )
            assign_args(func, node, ["X", "Y", "Z"])
            return node, "Z"
        case xc3_model_py.shader_database.Operation.SkinVectorX:
            # Reuse the node for other channels if possible.
            node = group_node(func, "SkinVectorXYZ", skin_vector_xyz_node_group)
            assign_args(func, node, ["X", "Y", "Z"])
            return node, "X"
        case xc3_model_py.shader_database.Operation.SkinVectorY:
            # Reuse the node for other channels if possible.
            node = group_node(func, "SkinVectorXYZ", skin_vector_xyz_node_group)
            assign_args(func, node, ["X", "Y", "Z"])
            return node, "Y"
        case xc3_model_py.shader_database.Operation.SkinVectorZ:
            # Reuse the node for other channels if possible.
            node = group_node(func, "SkinVectorXYZ", skin_vector_xyz_node_group)
            assign_args(func, node, ["X", "Y", "Z"])
            return node, "Z"
        case xc3_model_py.shader_database.Operation.SkinPointX:
            # Reuse the node for other channels if possible.
            node = group_node(func, "SkinPointXYZ", skin_point_xyz_node_group)
            assign_args(func, node, ["X", "Y", "Z"])
            return node, "X"
        case xc3_model_py.shader_database.Operation.SkinPointY:
            # Reuse the node for other channels if possible.
            node = group_node(func, "SkinPointXYZ", skin_point_xyz_node_group)
            assign_args(func, node, ["X", "Y", "Z"])
            return node, "Y"
        case xc3_model_py.shader_database.Operation.SkinPointZ:
            # Reuse the node for other channels if possible.
            node = group_node(func, "SkinPointXYZ", skin_point_xyz_node_group)
            assign_args(func, node, ["X", "Y", "Z"])
            return node, "Z"
        case xc3_model_py.shader_database.Operation.IsNaN:
            # TODO: is is possible to implement this check in Blender?
            node = group_node(func, "IsNan", is_nan_node_group)
            assign_args(func, node, ["Value"])
            return node, "Value"
        case xc3_model_py.shader_database.Operation.ValInfIntensityX:
            # Reuse the node for other channels if possible.
            node = group_node(func, "ValInfXYZ", val_inf_xyz_node_group)
            assign_args(func, node, ["X", "Y", "Z", "Strength"])
            return node, "X"
        case xc3_model_py.shader_database.Operation.ValInfIntensityY:
            # Reuse the node for other channels if possible.
            node = group_node(func, "ValInfXYZ", val_inf_xyz_node_group)
            assign_args(func, node, ["X", "Y", "Z", "Strength"])
            return node, "Y"
        case xc3_model_py.shader_database.Operation.ValInfIntensityZ:
            # Reuse the node for other channels if possible.
            node = group_node(func, "ValInfXYZ", val_inf_xyz_node_group)
            assign_args(func, node, ["X", "Y", "Z", "Strength"])
            return node, "Z"
        case _:
            raise ImportMaterialException(f"Unexpected Operation variant {func.op}")


def assign_index(
    i: int | None,
    assignment_outputs: list[
        tuple[bpy.types.Node, str] | float | tuple[float, float, float] | None
    ],
    links,
    output,
):
    if i is not None:
        node_output = assignment_outputs[i]
        if node_output is not None:
            try:
                # Assign floats directly to reduce links and improve load times.
                assign_float(output, node_output)
            except:
                node, output_name = node_output
                links.new(node.outputs[output_name], output)
        else:
            # Set defaults to match xc3_wgpu and make debugging easier.
            assign_float(output, 0.0)


def assign_value(
    value: xc3_model_py.shader_database.Value,
    assignment_outputs: list[tuple[bpy.types.Node, str] | None],
    nodes,
    links,
    textures,
    parameters: xc3_model_py.material.MaterialParameters,
    exprs: list[xc3_model_py.shader_database.OutputExpr],
) -> tuple[bpy.types.Node, str] | float | None:
    if (f := value.float()) is not None:
        # Don't create nodes or links for constants to improve loading times.
        return f
    elif ((i := value.int()) is not None) or ((i := value.uint()) is not None):
        node = nodes.new("FunctionNodeInputInt")
        node.integer = i
        return node, "Integer"
    elif (b := value.bool()) is not None:
        node = nodes.new("FunctionNodeInputBool")
        node.boolean = b
        return node, "Boolean"
    elif attribute := value.attribute():
        return assign_attribute(attribute, nodes, links)
    elif texture := value.texture():
        return assign_texture(texture, assignment_outputs, nodes, links, textures)
    elif parameter := value.parameter():
        f = parameters.get_parameter(parameter, exprs)
        if parameter.name != "U_Mate":
            # Assign non editable global values directly to simplify node setups.
            return f

        node = nodes.new("ShaderNodeValue")
        node.label = parameter_label(parameter)
        if f is not None:
            node.outputs[0].default_value = f
        return node, "Value"
    else:
        raise ImportMaterialException(f"Unexpected Value variant {value}")


def parameter_label(p: xc3_model_py.shader_database.Parameter) -> str:
    name = f"{p.name}.{p.field}"

    # TODO: use the label for the expr node and not the expr index
    if p.index is not None:
        name += f"[{p.index}]"

    if p.channel is not None:
        name += f".{p.channel}"

    return name


def assign_float(output, f):
    # This may be a float, RGBA, or XYZ socket.
    try:
        output.default_value = [f] * len(output.default_value)
    except:
        try:
            output.default_value = f
        except:
            try:
                # Assign XYZ to color socket.
                output.default_value = (f[0], f[1], f[2], 1.0)
            except:
                # Assign XYZ to float socket.
                output.default_value = f[0]


def assign_attribute(
    attribute: xc3_model_py.shader_database.Attribute, nodes, links
) -> tuple[bpy.types.Node, str]:
    node = import_attribute(attribute.name, nodes)
    return assign_channel(attribute.name, attribute.channel, node, nodes, links)


def assign_channel(
    name: str, channel: str | None, node, nodes, links
) -> tuple[bpy.types.Node, str]:
    output = channel_name(channel)
    if output == "Alpha":
        # Alpha isn't part of the RGB node.
        return node, "Alpha"
    else:
        # Avoid creating more than one separate RGB for each node.
        rgb_name = f"{name}.rgb"
        rgb_node = nodes.get(rgb_name)
        if rgb_node is None:
            rgb_node = nodes.new("ShaderNodeSeparateColor")
            rgb_node.name = rgb_name
            links.new(node.outputs["Color"], rgb_node.inputs["Color"])

        return rgb_node, output


def channel_name(channel: str | None) -> str:
    match channel:
        case "x":
            return "Red"
        case "y":
            return "Green"
        case "z":
            return "Blue"
        case "w":
            return "Alpha"

    # TODO: How to handle the None case?
    return "Red"


def assign_mix_rgba(
    func: xc3_model_py.shader_database.OutputExprFunc,
    assignment_outputs: list[tuple[bpy.types.Node, str] | None],
    nodes,
    links,
    blend_type: str,
) -> tuple[bpy.types.Node, str]:
    node = nodes.new("ShaderNodeMix")
    node.data_type = "RGBA"
    node.blend_type = blend_type
    node.name = func_name(func)

    if blend_type == "OVERLAY":
        node.inputs["Factor"].default_value = 1.0

    assign_index(func.args[0], assignment_outputs, links, node.inputs["A"])
    assign_index(func.args[1], assignment_outputs, links, node.inputs["B"])
    if len(func.args) == 3:
        assign_index(func.args[2], assignment_outputs, links, node.inputs["Factor"])

    return node, "Result"


def assign_texture(
    texture: xc3_model_py.shader_database.Texture,
    assignment_outputs: list[tuple[bpy.types.Node, str] | None],
    nodes,
    links,
    textures,
) -> tuple[bpy.types.Node, str]:
    name = texture_assignment_name(texture)

    # Don't use the above name for node caching for any of the texture nodes.
    # This ensures the correct channel is assigned for each assignment.
    rgba_name = f"{name}.rgba"
    node = nodes.get(rgba_name)
    if node is None:
        node = import_texture(rgba_name, texture.name, nodes, textures)

    assign_uvs(texture.texcoords, assignment_outputs, node, nodes, links)

    return assign_channel(name, texture.channel, node, nodes, links)


def assign_uvs(texcoords: list[int], assignment_outputs, node, nodes, links):
    # Texture coordinates can be made of multiple nodes.
    uv_name = f"uv{texcoords}"
    uv_node = nodes.get(uv_name)
    if uv_node is None:
        uv_node = nodes.new("ShaderNodeCombineXYZ")
        uv_node.name = uv_name

        if len(texcoords) >= 2:
            assign_index(
                texcoords[0],
                assignment_outputs,
                links,
                uv_node.inputs["X"],
            )
            assign_index(
                texcoords[1],
                assignment_outputs,
                links,
                uv_node.inputs["Y"],
            )

    links.new(uv_node.outputs["Vector"], node.inputs["Vector"])


def import_texture(
    name: str,
    label: str,
    nodes,
    textures: dict[str, tuple[bpy.types.Image | None, xc3_model_py.Sampler | None]],
):
    node = nodes.new("ShaderNodeTexImage")
    node.name = name
    node.label = label

    if label in textures:
        image, sampler = textures[label]
        node.image = image

        if sampler is not None:
            set_sampler(node, sampler)

    return node


def set_sampler(
    node: bpy.types.Node,
    sampler: xc3_model_py.Sampler | None,
):
    if sampler is not None:
        # TODO: Check if U and V have the same address mode.
        match sampler.address_mode_u:
            case xc3_model_py.AddressMode.ClampToEdge:
                node.extension = "EXTEND"
            case xc3_model_py.AddressMode.Repeat:
                node.extension = "REPEAT"
            case xc3_model_py.AddressMode.MirrorRepeat:
                node.extension = "MIRROR"
            case _:
                node.extension = "EXTEND"


def assign_math(
    func: xc3_model_py.shader_database.OutputExprFunc,
    assignment_outputs: list[tuple[bpy.types.Node, str] | None],
    nodes,
    links,
    op: str,
) -> tuple[bpy.types.Node, str]:
    node = nodes.new("ShaderNodeMath")
    node.operation = op
    node.name = func_name(func)

    for arg, input in zip(func.args, node.inputs):
        assign_index(arg, assignment_outputs, links, input)

    return node, "Value"


def func_name(func: xc3_model_py.shader_database.OutputExprFunc):
    return func_name_inner(str(func.op).removeprefix("Operation."), func.args, "")


def func_xyz_name(func: xc3_model_py.shader_database.OutputExprFuncXyz):
    return func_name_inner(
        str(func.op).removeprefix("OperationXyz."), func.args, "xyz_"
    )


def func_name_inner(op_name: str, args: list[int], prefix: str):
    # Node groups that have multiple outputs can share a node.
    replacements = [
        ("AddNormalX", "AddNormal"),
        ("AddNormalY", "AddNormal"),
        ("ReflectX", "Reflect"),
        ("ReflectY", "Reflect"),
        ("ReflectZ", "Reflect"),
        ("NormalMapX", "NormalMap"),
        ("NormalMapY", "NormalMap"),
        ("NormalMapZ", "NormalMap"),
        ("NormalMapIntensityX", "NormalMapIntensity"),
        ("NormalMapIntensityY", "NormalMapIntensity"),
        ("NormalMapIntensityZ", "NormalMapIntensity"),
        ("MonochromeX", "Monochrome"),
        ("MonochromeY", "Monochrome"),
        ("MonochromeZ", "Monochrome"),
        ("NormalizeX", "Normalize"),
        ("NormalizeY", "Normalize"),
        ("NormalizeZ", "Normalize"),
        ("MatMulPointProjX", "MatMulPointProj"),
        ("MatMulPointProjY", "MatMulPointProj"),
        ("MatMulPointProjZ", "MatMulPointProj"),
        ("MatMulPointInstanceX", "MatMulPointInstance"),
        ("MatMulPointInstanceY", "MatMulPointInstance"),
        ("MatMulPointInstanceZ", "MatMulPointInstance"),
        ("SkinVectorX", "SkinVector"),
        ("SkinVectorY", "SkinVector"),
        ("SkinVectorZ", "SkinVector"),
        ("SkinPointX", "SkinPoint"),
        ("SkinPointY", "SkinPoint"),
        ("SkinPointZ", "SkinPoint"),
        ("ValInfIntensityX", "ValInfIntensity"),
        ("ValInfIntensityY", "ValInfIntensity"),
        ("ValInfIntensityZ", "ValInfIntensity"),
    ]
    for old, new in replacements:
        if op_name.startswith(old):
            op_name = op_name.replace(old, new)
            break

    func_args = ", ".join(str(a) for a in args)
    name = f"{prefix}{op_name}({func_args})"
    return name


def texture_assignment_name(texture):
    coords = ", ".join(str(c) for c in texture.texcoords)
    return f"{texture.name}({coords})"


def assign_output_xyz(
    expr_xyz: xc3_model_py.shader_database.OutputExprXyz,
    assignment_outputs: list[tuple[bpy.types.Node, str] | None],
    assignment_outputs_xyz: list[tuple[bpy.types.Node, str] | None],
    nodes,
    links,
    textures: dict[str, tuple[bpy.types.Image | None, xc3_model_py.Sampler | None]],
    parameters: xc3_model_py.material.MaterialParameters,
    exprs: list[xc3_model_py.shader_database.OutputExpr],
) -> tuple[bpy.types.Node, str] | tuple[float, float, float] | None:
    if func := expr_xyz.func():
        result = assign_func_xyz(func, assignment_outputs_xyz, nodes, links)
        if result is not None:
            node, output = result
            return assign_xyz_channel(node, output, func.channel, nodes, links)
    elif value := expr_xyz.value():
        return assign_value_xyz(
            value, assignment_outputs, nodes, links, textures, parameters, exprs
        )


def assign_func_xyz(
    func: xc3_model_py.shader_database.OutputExprFuncXyz,
    assignment_outputs_xyz: list[tuple[bpy.types.Node, str] | None],
    nodes,
    links,
) -> tuple[bpy.types.Node, str] | None:
    def mix_rgba_node(ty):
        return assign_mix_xyz(
            func,
            assignment_outputs_xyz,
            nodes,
            links,
            ty,
        )

    def math_node(ty):
        return assign_math_xyz(
            func,
            assignment_outputs_xyz,
            nodes,
            links,
            ty,
        )

    def group_node(func, name, create_node_tree):
        return create_cached_func_xyz_group_node(nodes, func, name, create_node_tree)

    def assign_args(func, node, params):
        return assign_func_args(func, params, assignment_outputs_xyz, links, node)

    match func.op:
        case xc3_model_py.shader_database.OperationXyz.Unk:
            return None
        case xc3_model_py.shader_database.OperationXyz.Mix:
            return mix_rgba_node("MIX")
        case xc3_model_py.shader_database.OperationXyz.Mul:
            return math_node("MULTIPLY")
        case xc3_model_py.shader_database.OperationXyz.Div:
            return math_node("DIVIDE")
        case xc3_model_py.shader_database.OperationXyz.Add:
            return math_node("ADD")
        case xc3_model_py.shader_database.OperationXyz.Sub:
            return math_node("SUBTRACT")
        case xc3_model_py.shader_database.OperationXyz.Fma:
            return math_node("MULTIPLY_ADD")
        case xc3_model_py.shader_database.OperationXyz.MulRatio:
            node = nodes.new("ShaderNodeMix")
            node.data_type = "RGBA"
            node.blend_type = "MULTIPLY"
            node.name = func_xyz_name(func)
            assign_args(func, node, ["A", "B", "Factor"])
            return node, "Result"
        case xc3_model_py.shader_database.OperationXyz.Overlay:
            return mix_rgba_node("OVERLAY")
        case xc3_model_py.shader_database.OperationXyz.Overlay2:
            return mix_rgba_node("OVERLAY")
        case xc3_model_py.shader_database.OperationXyz.OverlayRatio:
            return mix_rgba_node("OVERLAY")
        case xc3_model_py.shader_database.OperationXyz.Power:
            node = group_node(func, "PowerXYZ", power_xyz_node_group)
            assign_args(func, node, ["Base", "Exponent"])
            return node, "Vector"
        case xc3_model_py.shader_database.OperationXyz.Min:
            return math_node("MINIMUM")
        case xc3_model_py.shader_database.OperationXyz.Max:
            return math_node("MAXIMUM")
        case xc3_model_py.shader_database.OperationXyz.Clamp:
            node = group_node(func, "ClampXYZ", clamp_xyz_node_group)
            assign_args(func, node, ["Value", "Min", "Max"])
            return node, "Vector"
        case xc3_model_py.shader_database.OperationXyz.Abs:
            return math_node("ABSOLUTE")
        case xc3_model_py.shader_database.OperationXyz.Fresnel:
            # TODO: Separate factors for xyz?
            node = group_node(func, "FresnelBlend", fresnel_blend_node_group)
            # TODO: normals?
            assign_args(func, node, ["Value"])
            return node, "Value"
        case xc3_model_py.shader_database.OperationXyz.Sqrt:
            node = group_node(func, "SqrtXYZ", sqrt_xyz_node_group)
            assign_args(func, node, ["Value"])
            return node, "Vector"
        case xc3_model_py.shader_database.OperationXyz.Reflect:
            return math_node("REFLECT")
        case xc3_model_py.shader_database.OperationXyz.Floor:
            return math_node("FLOOR")
        case xc3_model_py.shader_database.OperationXyz.Select:
            node = group_node(func, "SelectXYZ", select_xyz_node_group)
            assign_args(func, node, ["Factor", "A", "B"])
            return node, "Vector"
        case xc3_model_py.shader_database.OperationXyz.Equal:
            return math_node("COMPARE")
        case xc3_model_py.shader_database.OperationXyz.NotEqual:
            node = group_node(func, "NotEqualXYZ", not_equal_xyz_node_group)
            assign_args(func, node, ["A", "B"])
            return node, "Vector"
        case xc3_model_py.shader_database.OperationXyz.Less:
            node = group_node(func, "LessXYZ", less_xyz_node_group)
            assign_args(func, node, ["Value", "Threshold"])
            return node, "Vector"
        case xc3_model_py.shader_database.OperationXyz.Greater:
            node = group_node(func, "GreaterXYZ", greater_xyz_node_group)
            assign_args(func, node, ["Value", "Threshold"])
            return node, "Vector"
        case xc3_model_py.shader_database.OperationXyz.LessEqual:
            # TODO: node group for leq?
            node = group_node(func, "LessXYZ", less_xyz_node_group)
            assign_args(func, node, ["Value", "Threshold"])
            return node, "Vector"
        case xc3_model_py.shader_database.OperationXyz.GreaterEqual:
            # TODO: node group for geq?
            node = group_node(func, "GreaterXYZ", greater_xyz_node_group)
            assign_args(func, node, ["Value", "Threshold"])
            return node, "Vector"
        case xc3_model_py.shader_database.OperationXyz.NormalMap:
            node = group_node(func, "NormalMap", normal_map_node_group)
            assign_args(func, node, ["X", "Y"])
            return node, "Vector"
        case xc3_model_py.shader_database.OperationXyz.NormalMapIntensity:
            node = group_node(func, "NormalMap", normal_map_node_group)
            assign_args(func, node, ["X", "Y", "Strength"])
            return node, "Vector"
        case xc3_model_py.shader_database.OperationXyz.Monochrome:
            # TODO: handle monochrome x.x, y.y, z.z, factor.x
            node = group_node(
                func, "MonochromeXYZVector", monochrome_xyz_vector_node_group
            )
            assign_args(func, node, ["Vector", "Factor"])
            return node, "Vector"
        case xc3_model_py.shader_database.OperationXyz.Negate:
            node = nodes.new("ShaderNodeVectorMath")
            node.name = func_xyz_name(func)
            node.operation = "MULTIPLY"
            assign_args(func, node, [0])
            node.inputs[1].default_value = (-1.0, -1.0, -1.0)
            return node, "Vector"
        # TODO: Handle remaining operations
        case xc3_model_py.shader_database.OperationXyz.Float:
            node = group_node(func, "FloatXYZ", unary_passthrough_xyz_node_group)
            assign_args(func, node, ["Vector"])
            return node, "Vector"
        case xc3_model_py.shader_database.OperationXyz.Int:
            node = group_node(func, "IntXYZ", unary_passthrough_xyz_node_group)
            assign_args(func, node, ["Vector"])
            return node, "Vector"
        case xc3_model_py.shader_database.OperationXyz.Uint:
            node = group_node(func, "UintXYZ", unary_passthrough_xyz_node_group)
            assign_args(func, node, ["Vector"])
            return node, "Vector"
        case xc3_model_py.shader_database.OperationXyz.Truncate:
            node = group_node(func, "TruncateXYZ", truncate_xyz_node_group)
            assign_args(func, node, ["Value"])
            return node, "Vector"
        case xc3_model_py.shader_database.OperationXyz.FloatBitsToInt:
            node = group_node(
                func, "FloatBitsToIntXYZ", unary_passthrough_xyz_node_group
            )
            assign_args(func, node, ["Vector"])
            return node, "Vector"
        case xc3_model_py.shader_database.OperationXyz.IntBitsToFloat:
            node = group_node(
                func, "IntBitsToFloatXYZ", unary_passthrough_xyz_node_group
            )
            assign_args(func, node, ["Vector"])
            return node, "Vector"
        case xc3_model_py.shader_database.OperationXyz.UintBitsToFloat:
            node = group_node(
                func, "UintBitsToFloatXYZ", unary_passthrough_xyz_node_group
            )
            assign_args(func, node, ["Vector"])
            return node, "Vector"
        case xc3_model_py.shader_database.OperationXyz.InverseSqrt:
            node = group_node(func, "InverseSqrtXYZ", inverse_sqrt_xyz_node_group)
            assign_args(func, node, ["Value"])
            return node, "Vector"
        case xc3_model_py.shader_database.OperationXyz.Not:
            node = group_node(func, "NotXYZ", unary_passthrough_xyz_node_group)
            assign_args(func, node, ["Vector"])
            return node, "Vector"
        case xc3_model_py.shader_database.OperationXyz.LeftShift:
            node = group_node(func, "LeftShiftXYZ", binary_passthrough_xyz_node_group)
            assign_args(func, node, ["A", "B"])
            return node, "Vector"
        case xc3_model_py.shader_database.OperationXyz.RightShift:
            node = group_node(func, "RightShiftXYZ", binary_passthrough_xyz_node_group)
            assign_args(func, node, ["A", "B"])
            return node, "Vector"
        case xc3_model_py.shader_database.OperationXyz.Exp2:
            node = nodes.new("ShaderNodeVectorMath")
            node.name = func_xyz_name(func)
            node.operation = "POWER"
            node.inputs[0].default_value = (2.0, 2.0, 2.0)
            assign_args(func, node, [1])
            return node, "Vector"
        case xc3_model_py.shader_database.OperationXyz.Log2:
            node = group_node(func, "Log2XYZ", log2_xyz_node_group)
            assign_args(func, node, ["Vector"])
            return node, "Vector"
        case xc3_model_py.shader_database.OperationXyz.Sin:
            return math_node("SINE")
        case xc3_model_py.shader_database.OperationXyz.Cos:
            return math_node("COSINE")
        case xc3_model_py.shader_database.OperationXyz.Normalize:
            return math_node("NORMALIZE")
        case xc3_model_py.shader_database.OperationXyz.SkinVector:
            node = group_node(func, "SkinVector", skin_vector_node_group)
            assign_args(func, node, ["Vector"])
            return node, "Vector"
        case xc3_model_py.shader_database.OperationXyz.SkinPoint:
            node = group_node(func, "SkinVector", skin_point_node_group)
            assign_args(func, node, ["Vector"])
            return node, "Vector"
        case xc3_model_py.shader_database.OperationXyz.ValInfIntensity:
            node = group_node(func, "ValInfIntensity", val_inf_node_group)
            assign_args(func, node, ["Vector", "Strength"])
            return node, "Vector"
        case _:
            raise ImportMaterialException(f"Unexpected OperationXyz variant {func.op}")


def assign_xyz_channel(
    node,
    output_name,
    channel: xc3_model_py.shader_database.ChannelXyz | None,
    nodes,
    links,
) -> tuple[bpy.types.Node, str]:
    output = channel_xyz_name(channel)
    if output == "Vector":
        # Return the original output if all XYZ channels are used.
        return node, output_name
    else:
        # Avoid creating more than one separate XYZ for each node.
        xyz_name = f"{node.name}.xyz"
        xyz_node = nodes.get(xyz_name)
        if xyz_node is None:
            xyz_node = nodes.new("ShaderNodeSeparateXYZ")
            xyz_node.name = xyz_name
            links.new(node.outputs[output_name], xyz_node.inputs["Vector"])

        return xyz_node, output


def channel_xyz_name(channel: xc3_model_py.shader_database.ChannelXyz | None) -> str:
    match channel:
        case xc3_model_py.shader_database.ChannelXyz.Xyz:
            return "Vector"
        case xc3_model_py.shader_database.ChannelXyz.X:
            return "X"
        case xc3_model_py.shader_database.ChannelXyz.Y:
            return "Y"
        case xc3_model_py.shader_database.ChannelXyz.Z:
            return "Z"
        case xc3_model_py.shader_database.ChannelXyz.W:
            return "W"

    # TODO: How to handle the None case?
    return "Vector"


def assign_mix_xyz(
    func: xc3_model_py.shader_database.OutputExprFuncXyz,
    assignment_outputs_xyz: list[tuple[bpy.types.Node, str] | None],
    nodes,
    links,
    blend_type: str,
) -> tuple[bpy.types.Node, str]:
    # TODO: Custom nodes with vector math to support negative values?
    node = nodes.new("ShaderNodeMix")
    node.data_type = "RGBA"
    node.blend_type = blend_type
    node.name = func_xyz_name(func)

    if blend_type == "OVERLAY":
        node.inputs["Factor"].default_value = 1.0

    assign_index(
        func.args[0],
        assignment_outputs_xyz,
        links,
        node.inputs["A"],
    )
    assign_index(
        func.args[1],
        assignment_outputs_xyz,
        links,
        node.inputs["B"],
    )
    if len(func.args) == 3:
        assign_index(
            func.args[2],
            assignment_outputs_xyz,
            links,
            node.inputs["Factor"],
        )

    return node, "Result"


def assign_math_xyz(
    func,
    assignments_xyz: list[tuple[bpy.types.Node, str] | None],
    nodes,
    links,
    op: str,
) -> tuple[bpy.types.Node, str]:
    node = nodes.new("ShaderNodeVectorMath")
    node.operation = op
    node.name = func_xyz_name(func)

    for arg, input in zip(func.args, node.inputs):
        assign_index(
            arg,
            assignments_xyz,
            links,
            input,
        )

    return node, "Vector"


def assign_value_xyz(
    value: xc3_model_py.shader_database.ValueXyz,
    assignment_outputs: list[tuple[bpy.types.Node, str] | None],
    nodes,
    links,
    textures,
    parameters: xc3_model_py.material.MaterialParameters,
    exprs: list[xc3_model_py.shader_database.OutputExpr],
) -> tuple[bpy.types.Node, str] | tuple[float, float, float] | None:
    if (floats := value.float()) is not None:
        # Don't create nodes or links for constants to improve loading times.
        return floats
    elif attribute := value.attribute():
        return assign_attribute_xyz(attribute, nodes, links)
    elif texture := value.texture():
        return assign_texture_xyz(texture, assignment_outputs, nodes, links, textures)
    elif parameter := value.parameter():
        return assign_parameter_xyz(parameter, nodes, parameters, exprs)
    else:
        raise ImportMaterialException(f"Unexpected ValueXyz variant {value}")


def assign_parameter_xyz(
    parameter: xc3_model_py.shader_database.ParameterXyz,
    nodes,
    parameters: xc3_model_py.material.MaterialParameters,
    exprs: list[xc3_model_py.shader_database.OutputExpr],
) -> tuple[bpy.types.Node, str] | tuple[float, float, float] | None:
    # Assign the vector by treating the access as 3 scalar parameters.
    channels = [None, None, None]
    if parameter.channel is not None:
        match parameter.channel:
            case xc3_model_py.shader_database.ChannelXyz.Xyz:
                channels = ["x", "y", "z"]
            case xc3_model_py.shader_database.ChannelXyz.X:
                channels = ["x", "x", "x"]
            case xc3_model_py.shader_database.ChannelXyz.Y:
                channels = ["y", "y", "y"]
            case xc3_model_py.shader_database.ChannelXyz.Z:
                channels = ["z", "z", "z"]

    xyz_values = [0.0, 0.0, 0.0]
    for i, channel in enumerate(channels):
        f = parameters.get_parameter(
            xc3_model_py.shader_database.Parameter(
                parameter.name,
                parameter.field,
                parameter.index,
                parameter.index2,
                channel,
            ),
            exprs,
        )
        if f is not None:
            xyz_values[i] = f

    if parameter.name != "U_Mate":
        # Assign non editable global values directly to simplify node setups.
        return xyz_values

    node = nodes.new("ShaderNodeCombineXYZ")
    node.label = parameter_label_xyz(parameter)

    for value, component in zip(xyz_values, "XYZ"):
        node.inputs[component].default_value = value

    return node, "Vector"


def parameter_label_xyz(p: xc3_model_py.shader_database.ParameterXyz) -> str:
    name = f"{p.name}.{p.field}"

    # TODO: use the label for the expr node and not the expr index
    if p.index is not None:
        name += f"[{p.index}]"

    if p.channel is not None:
        match p.channel:
            case xc3_model_py.shader_database.ChannelXyz.Xyz:
                name += ".xyz"
            case xc3_model_py.shader_database.ChannelXyz.X:
                name += ".xxx"
            case xc3_model_py.shader_database.ChannelXyz.Y:
                name += ".yyy"
            case xc3_model_py.shader_database.ChannelXyz.Z:
                name += ".zzz"

    return name


def assign_attribute_xyz(
    attribute: xc3_model_py.shader_database.AttributeXyz, nodes, links
) -> tuple[bpy.types.Node, str] | None:
    node = import_attribute(attribute.name, nodes)
    return assign_channel_xyz(attribute.name, attribute.channel, node, nodes, links)


def import_attribute(name: str, nodes) -> bpy.types.Node:
    node = nodes.get(name)
    if node is None:
        node = nodes.new("ShaderNodeAttribute")
        node.name = name

        if name == "vPos":
            node.attribute_name = "position"
        elif name == "vNormal":
            node.attribute_name = "VertexNormal"
        elif name == "vColor":
            node.attribute_name = "VertexColor"
        elif name == "vBlend":
            node.attribute_name = "Blend"
        else:
            for i in range(9):
                if name == f"vTex{i}":
                    node.attribute_name = f"TexCoord{i}"
                    break
    return node


def assign_channel_xyz(
    name: str,
    channel: xc3_model_py.shader_database.ChannelXyz | None,
    node,
    nodes,
    links,
) -> tuple[bpy.types.Node, str] | None:
    match channel:
        case xc3_model_py.shader_database.ChannelXyz.Xyz:
            return node, "Color"
        case xc3_model_py.shader_database.ChannelXyz.X:
            return assign_channel(name, "x", node, nodes, links)
        case xc3_model_py.shader_database.ChannelXyz.Y:
            return assign_channel(name, "y", node, nodes, links)
        case xc3_model_py.shader_database.ChannelXyz.Z:
            return assign_channel(name, "z", node, nodes, links)
        case xc3_model_py.shader_database.ChannelXyz.W:
            return assign_channel(name, "w", node, nodes, links)
        case _:
            return node, "Color"


# TODO: Share code with scalar version.
def assign_texture_xyz(
    texture: xc3_model_py.shader_database.TextureXyz,
    assignment_outputs: list[tuple[bpy.types.Node, str] | None],
    nodes,
    links,
    textures,
) -> tuple[bpy.types.Node, str] | None:
    name = texture_assignment_name(texture)

    # Don't use the above name for node caching for any of the texture nodes.
    # This ensures the correct channel is assigned for each assignment.
    rgba_name = f"{name}.rgba"
    node = nodes.get(rgba_name)
    if node is None:
        node = import_texture(rgba_name, texture.name, nodes, textures)

    # XYZ texture coordinate assignments still use the regular scalar assignments.
    assign_uvs(texture.texcoords, assignment_outputs, node, nodes, links)

    return assign_channel_xyz(name, texture.channel, node, nodes, links)


def used_assignments(
    output_assignments: xc3_model_py.material.OutputAssignments,
) -> tuple[set[int], set[int]]:
    visited = set()
    visited_xyz = set()

    exprs = output_assignments.exprs
    exprs_xyz = output_assignments.exprs_xyz
    outputs = output_assignments.output_assignments

    if outputs[0].xyz is not None:
        add_used_xyz_assignments(visited, visited_xyz, exprs, exprs_xyz, outputs[0].xyz)
    else:
        add_used_assignments(visited, exprs, outputs[0].x)
        add_used_assignments(visited, exprs, outputs[0].y)
        add_used_assignments(visited, exprs, outputs[0].z)

    add_used_assignments(visited, exprs, outputs[0].w)

    add_used_assignments(visited, exprs, outputs[1].x)
    add_used_assignments(visited, exprs, outputs[1].y)

    add_used_assignments(visited, exprs, outputs[2].x)
    add_used_assignments(visited, exprs, outputs[2].y)
    add_used_assignments(visited, exprs, outputs[2].z)

    if outputs[5].xyz is not None:
        add_used_xyz_assignments(visited, visited_xyz, exprs, exprs_xyz, outputs[5].xyz)
    else:
        add_used_assignments(visited, exprs, outputs[5].x)
        add_used_assignments(visited, exprs, outputs[5].y)
        add_used_assignments(visited, exprs, outputs[5].z)

    return visited, visited_xyz


def add_used_assignments(
    visited: set[int],
    assignments: list[xc3_model_py.shader_database.OutputExpr],
    i: int | None,
):
    if i is not None and i not in visited:
        visited.add(i)

        assignment = assignments[i]
        if func := assignment.func():
            for arg in func.args:
                add_used_assignments(visited, assignments, arg)
        elif (value := assignment.value()) and (texture := value.texture()):
            for coord in texture.texcoords:
                add_used_assignments(visited, assignments, coord)


def add_used_xyz_assignments(
    visited: set[int],
    visited_xyz: set[int],
    exprs: list[xc3_model_py.shader_database.OutputExpr],
    exprs_xyz: list[xc3_model_py.shader_database.OutputExprXyz],
    i: int,
):
    if i not in visited_xyz:
        visited_xyz.add(i)

        assignment = exprs_xyz[i]
        if func := assignment.func():
            for arg in func.args:
                add_used_xyz_assignments(visited, visited_xyz, exprs, exprs_xyz, arg)
        elif (value := assignment.value()) and (texture := value.texture()):
            # Collect the scalar assignments for texture coordinates.
            for coord in texture.texcoords:
                add_used_assignments(visited, exprs, coord)


def create_cached_func_group_node(
    nodes,
    func: xc3_model_py.shader_database.OutputExprFunc,
    node_group_name: str,
    create_node_tree,
) -> bpy.types.Node:
    name = func_name(func)
    node = nodes.get(name)
    if node is None:
        node = create_node_group(nodes, node_group_name, create_node_tree)
        node.name = name

    return node


def assign_func_args(
    func: xc3_model_py.shader_database.OutputExprFunc,
    params: list[int | str],
    assignment_outputs: list[tuple[bpy.types.Node, str] | None],
    links,
    node: bpy.types.Node,
):
    for i, param in zip(func.args, params):
        assign_index(i, assignment_outputs, links, node.inputs[param])


def create_cached_func_xyz_group_node(
    nodes,
    func: xc3_model_py.shader_database.OutputExprFuncXyz,
    node_group_name: str,
    create_node_tree,
) -> bpy.types.Node:
    name = func_xyz_name(func)
    node = nodes.get(name)
    if node is None:
        node = create_node_group(nodes, node_group_name, create_node_tree)
        node.name = name

    return node
