# this is completely unrelated to the library: We compare the L2 - Hdiv - H1 - L2 - hierarchy to the previous test cases:

using Gridap
using LinearAlgebra
using SparseArrays
using EPMAfem.SphericalHarmonicsModels
using EPMAfem.SphericalHarmonicsModels: CircularHarmonic, get_transport_coefficient, is_even_in, is_odd_in, is_even, is_odd
using EPMAfem.SphericalHarmonicsModels: get_cached_boundary_coefficient, circular_harmonics, degree, order
using EPMAfem.Dimensions
using EPMAfem
using Plots
using SpecialFunctions
using Serialization
using LaTeXStrings
using DataFrames
using Pardiso
using StaticArrays
using Distributions

function interpolable(f::CellField)
    interp = Gridap.CellData.Interpolable(f; searchmethod=Gridap.CellData.KDTreeSearch(; num_nearest_vertices=5))
    rand_point = VectorValue(0.0, 0.0)
    cache = Gridap.Arrays.return_cache(interp, rand_point)
    return x -> Gridap.Arrays.evaluate!(cache, interp, x)
end

# MAIN FILE
abstract type BoundaryCondition end

struct Inflow <: BoundaryCondition
    bc::Symbol
    g::Function
end

struct Specular <: BoundaryCondition
    bc::Symbol
end

struct Maxwell <: BoundaryCondition
    bc::Symbol
    α::Float64
end

dissipative_weight(::Inflow) = 1.0
dissipative_weight(::Specular) = 0.0 # never used
dissipative_weight(bc::Maxwell) = (2-bc.α)/bc.α # 

function bc_to_dim(bc)
    if bc == :left || bc == :right
        return EPMAfem.Dimensions.Z()
    elseif bc == :top || bc == :bottom
        return EPMAfem.Dimensions.X()
    else
        error("$bc not known")
    end
end

function bc_to_tags(bc)
    if bc == :left
        return ["tag_7", "tag_3", "tag_1"]
    elseif bc == :right
        return ["tag_8", "tag_2", "tag_4"]
    elseif bc == :bottom
        return ["tag_5", "tag_1", "tag_2"]
    elseif bc == :top
        return ["tag_6", "tag_4", "tag_3"]
    else
        error("$bc not known")
    end
end

function collect_dirichlet_tags(bcs, deg)
    @assert deg >= 1
    chs = [CircularHarmonic(deg, 0), CircularHarmonic(deg, 1)]
    tag_mask = Dict{String, Tuple{Bool, Bool}}()
    for bc in bcs
        if bc isa Inflow
        elseif bc isa Specular || (bc isa Maxwell && deg == 1)
            for tag in bc_to_tags(bc.bc)
                if !haskey(tag_mask, tag)
                    tag_mask[tag] = (false, false)
                end
                dim = bc_to_dim(bc.bc)
                tag_mask[tag] = tag_mask[tag] .|| (is_odd_in(chs[1], dim), is_odd_in(chs[2], dim))
            end
        end
    end
    return collect(keys(tag_mask)), collect(values(tag_mask))
end

function separate_dirichlet_tags(tags, masks)
    tags0 = empty(tags)
    tags1 = empty(tags)
    for (tag, mask) in zip(tags, masks)
        if mask[1]
            push!(tags0, tag)
        end
        if mask[2]
            push!(tags1, tag)
        end
    end
    return tags0, tags1
end

function get_spaces(model, hierarchy_variant, bcs, deg, order=0)
    @assert [bc.bc for bc in bcs] == [:left, :right, :bottom, :top] # check that all bcs are set
    if deg == 0
        if hierarchy_variant == :L2_H1 || hierarchy_variant == :L2_Hdiv_H1_H1 || hierarchy_variant == :L2_Hdiv_Q
            V = TestFESpace(model, ReferenceFE(lagrangian, Float64, order), conformity=:L2)
            U = TrialFESpace(V)
            return (U=U, V=V)
        elseif hierarchy_variant == :H1_L2
            V = TestFESpace(model, ReferenceFE(lagrangian, Float64, order+1), conformity=:H1)
            U = TrialFESpace(V)
            return (U=U, V=V)
        end
    elseif (deg == 1 && hierarchy_variant == :L2_Hdiv_H1_H1) || (isodd(deg) && hierarchy_variant == :L2_Hdiv_Q)
        dirichlet_tags, dirichlet_masks = collect_dirichlet_tags(bcs, deg)
        # V = TestFESpace(model, ReferenceFE(bdm, Float64, order+1), conformity=:Hdiv, dirichlet_tags=dirichlet_tags)
        V = TestFESpace(model, ReferenceFE(raviart_thomas, Float64, order), conformity=:Hdiv, dirichlet_tags=dirichlet_tags)
        U = TrialFESpace(V, [VectorValue(0.0, 0.0) for d in dirichlet_tags])
        return (U=U, V=V)
    elseif iseven(deg) && hierarchy_variant == :L2_Hdiv_Q
        dirichlet_tags, dirichlet_masks = collect_dirichlet_tags(bcs, deg)
        tags1, tags2 = separate_dirichlet_tags(dirichlet_tags, dirichlet_masks)
        V0 = TestFESpace(model, ReferenceFE(lagrangian, Float64, order), conformity=:L2, dirichlet_tags=tags1)
        V1 = TestFESpace(model, ReferenceFE(lagrangian, Float64, order+1), conformity=:H1, dirichlet_tags=tags2)
        V = MultiFieldFESpace([V0, V1])
        U = MultiFieldFESpace([TrialFESpace(V0, 0.0), TrialFESpace(V1, 0.0)])
        return (U=U, V=V)
    elseif hierarchy_variant == :L2_Hdiv_H1_H1
        dirichlet_tags, dirichlet_masks = collect_dirichlet_tags(bcs, deg)
        V = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{2,Float64}, order+1), conformity=:H1, dirichlet_tags=dirichlet_tags, dirichlet_masks=dirichlet_masks)
        U = TrialFESpace(V, [VectorValue(0.0, 0.0) for d in dirichlet_tags])
        return (U=U, V=V)
    elseif hierarchy_variant == :L2_H1 || hierarchy_variant == :H1_L2
        dirichlet_tags, dirichlet_masks = collect_dirichlet_tags(bcs, deg)
        @assert length(dirichlet_tags) == 0
        if (iseven(deg) && hierarchy_variant == :L2_H1) || (isodd(deg) && hierarchy_variant == :H1_L2)
            V = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{2,Float64}, order), conformity=:L2)
            U = TrialFESpace(V)
        else
            V = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{2,Float64}, order+1), conformity=:H1)
            U = TrialFESpace(V)
        end
        return (U=U, V=V)
    end
    error("error!")
end

function gridap_setup(model, hierarchy_variant, bcs, N, order=0)
    # trian and measure
    Ω = Triangulation(model)
    dx = Measure(Ω, 2*(order+1) + 2)

    ΓdΓn = Dict(
        bc.bc => begin
            Γs = BoundaryTriangulation(model, tags=bc_to_tags(bc.bc))
            (Γ=Γs, dΓ=Measure(Γs, 2*(order+1) + 2), n = get_normal_vector(Γs))
        end
        for bc in bcs
    )

    # construct the spaces and enforce the (required) boundary conditions essentially
    spaces = Dict(l => get_spaces(model, hierarchy_variant, bcs, l, order) for l in 0:N)

    gridap_args = (Ω, dx, ΓdΓn)
    return spaces, gridap_args
end


# CIRCULAR HARMONICS EXTENSIONS
function get_skew_sym_boundary_coefficient(ch1::CircularHarmonic, ch2::CircularHarmonic, dim)
    # first harmonic ch1 is test function $\phi$ (julia convention: column major)
    # second harmonic ch2 is trial function $\psi$

    if ch1 > ch2 && is_odd_in(ch2, dim) && is_even_in(ch1, dim) && ch2.degree > 0
        return get_transport_coefficient(ch1, ch2, dim)
    elseif ch2 > ch1 && is_odd_in(ch1, dim) && is_even_in(ch2, dim) && ch1.degree > 0
        return -get_transport_coefficient(ch1, ch2, dim)
    else
        return 0.0
    end
end

# BASIC VARIABLE INDEXING
function n_variables_part(spaces, deg)
    return num_free_dofs(spaces[deg].U)
end

function n_variables(spaces)
    return sum(num_free_dofs(s.U) for s in values(spaces))
end

function n_variables_range(spaces, deg)
    start = 0
    for i in 0:(deg-1)
        start += n_variables_part(spaces, i)
    end
    return (start+1):(start+n_variables_part(spaces, deg))
end

function PN(spaces)
    return maximum(keys(spaces))
end

# MASS OPERATOR

struct MassOperator{VolMeasure} <: Function
    dx::VolMeasure
end

function (m::MassOperator)(u, v)
    return ∫(dot(u, v))m.dx
end

function assemble_mass_matrix_part(space, (Ω, dx, ΓdΓn))
    return assemble_matrix(MassOperator(dx), space.U, space.V)
end

function assemble_mass_matrix(spaces, gridap_args, weights=[1.0 for l in 0:PN(spaces)])
    return blockdiag((weight*assemble_mass_matrix_part(spaces[l], gridap_args) for (weight, l) in zip(weights, 0:PN(spaces)))...)
end

# TRANSPORT OPERATOR
val0(f) = dot(VectorValue(1.0, 0.0), f)
val0(f::Gridap.MultiField.MultiFieldCellField) = f[1]
val1(f) = dot(VectorValue(0.0, 1.0), f)
val1(f::Gridap.MultiField.MultiFieldCellField) = f[2]

val_z(u) = dot(VectorValue(1.0, 0.0), u)
val_x(u) = dot(VectorValue(0.0, 1.0), u)

∂z(f) = dot(VectorValue(1.0, 0.0), ∇(f))
∂z0(f) = dot(VectorValue(1.0, 0.0), dot(∇(f), VectorValue(1.0, 0.0)))
∂x(f) = dot(VectorValue(0.0, 1.0), ∇(f))
∂x1(f) = dot(VectorValue(0.0, 1.0), dot(∇(f), VectorValue(0.0, 1.0)))

# (assembles the lower left diagonal blocks of the transport operator, the other matrices are mirrored)
struct TransportOperator{IntByParts,N_test,N_trial,VolMeasure} <: Function
    dx::VolMeasure
    coeffs::@NamedTuple{z::SMatrix{N_test,N_trial,Float64}, x::SMatrix{N_test,N_trial,Float64}}
end
function TransportOperator{IntByParts}(dx, coeffs) where IntByParts
    N_test = size(coeffs.z, 1)
    N_trial = size(coeffs.z, 2)
    @assert size(coeffs.x, 1) == N_test
    @assert size(coeffs.x, 2) == N_trial
    TransportOperator{IntByParts,N_test,N_trial,typeof(dx)}(dx, coeffs)
end

function (t::TransportOperator{:IntByParts,2,2})(u, v)
    return ∫(-val0(u)*t.coeffs.z[0+1, 0+1]*∂z(val0(v)) - val0(u)*t.coeffs.z[1+1, 0+1]*∂z(val1(v)) - val1(u)*t.coeffs.z[0+1, 1+1]*∂z(val0(v)) - val1(u)*t.coeffs.z[1+1, 1+1]*∂z(val1(v))
             -val0(u)*t.coeffs.x[0+1, 0+1]*∂x(val0(v)) - val0(u)*t.coeffs.x[1+1, 0+1]*∂x(val1(v)) - val1(u)*t.coeffs.x[0+1, 1+1]*∂x(val0(v)) - val1(u)*t.coeffs.x[1+1, 1+1]*∂x(val1(v)))t.dx
end
function (t::TransportOperator{:NoIntByParts,2,2})(u, v)
    return ∫(∂z(val0(u))*t.coeffs.z[0+1, 0+1]*val0(v) + ∂z(val0(u))*t.coeffs.z[1+1, 0+1]*val1(v) + ∂z(val1(u))*t.coeffs.z[0+1, 1+1]*val0(v) + ∂z(val1(u))*t.coeffs.z[1+1, 1+1]*val1(v)
             + ∂x(val0(u))*t.coeffs.x[0+1, 0+1]*val0(v) + ∂x(val0(u))*t.coeffs.x[1+1, 0+1]*val1(v) + ∂x(val1(u))*t.coeffs.x[0+1, 1+1]*val0(v) + ∂x(val1(u))*t.coeffs.x[1+1, 1+1]*val1(v))t.dx
end
function (t::TransportOperator{:IntByParts,2,1})(u, v)
    @assert (t.coeffs.z[1+1, 0+1] == 0) && (t.coeffs.x[0+1, 0+1] == 0) && (t.coeffs.z[0+1, 0+1] == t.coeffs.x[1+1, 0+1])
    coeff = t.coeffs.z[0+1, 0+1]
    return ∫(-u*coeff*(divergence(v)))t.dx
end
function (t::TransportOperator{:NoIntByParts,2,1})(u, v)
    @assert (t.coeffs.z[1+1, 0+1] == 0) && (t.coeffs.x[0+1, 0+1] == 0) && (t.coeffs.z[0+1, 0+1] == t.coeffs.x[1+1, 0+1])
    coeff = t.coeffs.z[0+1, 0+1]
    return ∫(∂z(u)*coeff*val0(v) + ∂x(u)*coeff*val1(v))t.dx
end

# L2_Hdiv_Q
# this means that the trial function is even[-I] (the test function therefore odd[-I])
function (t::TransportOperator{(:L2_Hdiv_Q, true), 2, 1})(u, v)
    @assert (t.coeffs.z[1+1, 0+1] == 0) && (t.coeffs.x[0+1, 0+1] == 0) && (t.coeffs.z[0+1, 0+1] == t.coeffs.x[1+1, 0+1])
    coeff = t.coeffs.z[0+1, 0+1]
    return ∫(-u*coeff*(divergence(v)))t.dx
end
# this means that the trial function is odd[-I] and an RT field (the test function therefore even[-I] and a multifield)
function (t::TransportOperator{(:L2_Hdiv_Q, false), 2, 2})(u, v)
    @assert iszero(t.coeffs.z[1+1, 0+1]) && iszero(t.coeffs.z[0+1, 1+1])
    @assert iszero(t.coeffs.x[0+1, 0+1]) && iszero(t.coeffs.x[1+1, 1+1])
    u = u[1]
    return ∫(∂z0(u)*t.coeffs.z[0+1, 0+1]*val0(v) - val1(u)*t.coeffs.z[1+1, 1+1]*∂z(val1(v))
             -val0(u)*t.coeffs.x[1+1, 0+1]*∂x(val1(v)) + ∂x1(u)*t.coeffs.x[0+1, 1+1]*val0(v))t.dx
end
# this means that the trial function is even[-I] and an multifield (the test function therefore odd[-I] and an rt field)
function (t::TransportOperator{(:L2_Hdiv_Q, true), 2, 2})(u, v)
    @assert iszero(t.coeffs.z[1+1, 0+1]) && iszero(t.coeffs.z[0+1, 1+1])
    @assert iszero(t.coeffs.x[0+1, 0+1]) && iszero(t.coeffs.x[1+1, 1+1])
    v = v[1]
    return ∫(-val0(u)*t.coeffs.z[0+1, 0+1]*∂z0(v) + ∂z(val1(u))*t.coeffs.z[1+1, 1+1]*val1(v)
             -val0(u)*t.coeffs.x[1+1, 0+1]*∂x1(v) + ∂x(val1(u))*t.coeffs.x[0+1, 1+1]*val0(v))t.dx
end

function get_transport_coeffs(deg_test, deg_trial)
    if deg_test == 0
        return (
            z=@SMatrix[
            get_transport_coefficient(CircularHarmonic(deg_test, 0), CircularHarmonic(deg_trial, 0), Dimensions.Z()) get_transport_coefficient(CircularHarmonic(deg_test, 0), CircularHarmonic(deg_trial, 1), Dimensions.Z())
    ],
            x=@SMatrix[
            get_transport_coefficient(CircularHarmonic(deg_test, 0), CircularHarmonic(deg_trial, 0), Dimensions.X()) get_transport_coefficient(CircularHarmonic(deg_test, 0), CircularHarmonic(deg_trial, 1), Dimensions.X())
    ]
        )
    elseif deg_trial == 0
        return (
            z=@SMatrix[
                get_transport_coefficient(CircularHarmonic(deg_test, 0), CircularHarmonic(deg_trial, 0), Dimensions.Z())
                get_transport_coefficient(CircularHarmonic(deg_test, 1), CircularHarmonic(deg_trial, 0), Dimensions.Z())
            ],
            x=@SMatrix[
                get_transport_coefficient(CircularHarmonic(deg_test, 0), CircularHarmonic(deg_trial, 0), Dimensions.X())
                get_transport_coefficient(CircularHarmonic(deg_test, 1), CircularHarmonic(deg_trial, 0), Dimensions.X())
            ]
        )
    else
        return (
            z=@SMatrix[
                get_transport_coefficient(CircularHarmonic(deg_test, 0), CircularHarmonic(deg_trial, 0), Dimensions.Z()) get_transport_coefficient(CircularHarmonic(deg_test, 0), CircularHarmonic(deg_trial, 1), Dimensions.Z())
                get_transport_coefficient(CircularHarmonic(deg_test, 1), CircularHarmonic(deg_trial, 0), Dimensions.Z()) get_transport_coefficient(CircularHarmonic(deg_test, 1), CircularHarmonic(deg_trial, 1), Dimensions.Z())
            ],
            x=@SMatrix[
                get_transport_coefficient(CircularHarmonic(deg_test, 0), CircularHarmonic(deg_trial, 0), Dimensions.X()) get_transport_coefficient(CircularHarmonic(deg_test, 0), CircularHarmonic(deg_trial, 1), Dimensions.X())
                get_transport_coefficient(CircularHarmonic(deg_test, 1), CircularHarmonic(deg_trial, 0), Dimensions.X()) get_transport_coefficient(CircularHarmonic(deg_test, 1), CircularHarmonic(deg_trial, 1), Dimensions.X())
            ]
        )
    end
end

function assemble_transport_matrix_part(hierarchy_variant, deg, spaces, (Ω, dx, ΓdΓn))
    # this assembles the transport matrix where trial function is of degree deg and the test function is of degree deg + 1
    @assert deg >= 0

    U, _ = spaces[deg]
    _, V = spaces[deg+1]

    coeffs = get_transport_coeffs(deg+1, deg)
    if hierarchy_variant == :L2_Hdiv_H1_H1
        B_part = assemble_matrix(TransportOperator{:IntByParts}(dx, coeffs), U, V)
        return dropzeros!(B_part)
    elseif (hierarchy_variant == :L2_H1 && iseven(deg)) || (hierarchy_variant == :H1_L2 && isodd(deg))
        B_part = assemble_matrix(TransportOperator{:IntByParts}(dx, coeffs), U, V)
        return dropzeros!(B_part)
    elseif (hierarchy_variant == :L2_H1 && isodd(deg)) || (hierarchy_variant == :H1_L2 && iseven(deg))
        B_part = assemble_matrix(TransportOperator{:NoIntByParts}(dx, coeffs), U, V)
        return dropzeros!(B_part)
    elseif hierarchy_variant == :L2_Hdiv_Q
        if iseven(deg) && deg == 0 # U is L2 and V is RT
            B_part = assemble_matrix(TransportOperator{(:L2_Hdiv_Q, iseven(deg))}(dx, coeffs), U, V)
        elseif isodd(deg) # U is RT and V is Multi
            B_part = assemble_matrix(TransportOperator{(:L2_Hdiv_Q, false)}(dx, coeffs), MultiFieldFESpace([U]), V)
        elseif iseven(deg) # U is Multi and V is RT
            B_part = assemble_matrix(TransportOperator{(:L2_Hdiv_Q, true)}(dx, coeffs), U, MultiFieldFESpace([V]))
        end
        return dropzeros!(B_part)
    end
    error("ohh no")
end

function assemble_transport_matrix(hierarchy_variant, spaces, gridap_args)
    # this assembles the transport matrix where trial function is of degrees i, therefore the test function is of degrees i+1 (the lower left blocks of the transport operator)
    N  = PN(spaces)
    Bs = [assemble_transport_matrix_part(hierarchy_variant, i, spaces, gridap_args) for i in 0:N-1]
    blocks = [
        (j == i+1) ? Bs[i+1] : 
        (j == i-1) ? -(Bs[j+1]') : 
            spzeros(n_variables_part(spaces, j), n_variables_part(spaces, i))
        for i in 0:N, j in 0:N
    ]
    # return blocks
    return hvcat(N+1, blocks...)
end

# DISSIPATIVE BOUNDARY MATRIX
struct DissipativeBoundaryOperator{N_test,N_trial,TraceMeasure,Normal} <: Function
    dΓ::TraceMeasure
    n::Normal
    coeffs::@NamedTuple{z::SMatrix{N_test,N_trial,Float64}, x::SMatrix{N_test,N_trial,Float64}}
end
function DissipativeBoundaryOperator(dΓ, n, coeffs)
    N_test = size(coeffs.z, 1)
    N_trial = size(coeffs.z, 2)
    @assert size(coeffs.x, 1) == N_test
    @assert size(coeffs.x, 2) == N_trial
    DissipativeBoundaryOperator{N_test,N_trial,typeof(dΓ),typeof(n)}(dΓ, n, coeffs)
end

function (t::DissipativeBoundaryOperator{1,1})(u, v)
    return ∫(abs(val_z(t.n))*(u*t.coeffs.z[0+1, 0+1]*v) + abs(val_x(t.n))*(u*t.coeffs.x[0+1, 0+1]*v))t.dΓ
end
function (t::DissipativeBoundaryOperator{1,2})(u, v)
    return ∫(abs(val_z(t.n))*dot(u, VectorValue(t.coeffs.z))*v + abs(val_x(t.n))*dot(u, VectorValue(t.coeffs.x))*v)t.dΓ
end
function (t::DissipativeBoundaryOperator{2,1})(u, v)
    return ∫(abs(val_z(t.n))*u*(dot(VectorValue(t.coeffs.z), v)) + abs(val_x(t.n))*u*(dot(VectorValue(t.coeffs.x), v)))t.dΓ
end
bil(C, u, v) = val0(v)*(C[1,1]*val0(u) + C[1,2]*val1(u)) +
               val1(v)*(C[2,1]*val0(u) + C[2,2]*val1(u))
function (t::DissipativeBoundaryOperator{2,2})(u, v)
    return ∫(abs(val_z(t.n))*bil(t.coeffs.z, u, v) + abs(val_x(t.n))*bil(t.coeffs.x, u, v))t.dΓ
end
# function (t::DissipativeBoundaryOperator{2,2})(u, v)
#     return ∫(abs(val_z(t.n))*dot(v, dot(TensorValue(t.coeffs.z), u)) + abs(val_x(t.n))*dot(v, dot(TensorValue(t.coeffs.x), u)))t.dΓ
# end

function get_dissipative_coeff(hierarchy_variant, ch0, ch1, dim)
    if hierarchy_variant == :L2_Hdiv_H1_H1 || hierarchy_variant == :L2_Hdiv_Q
        return (is_odd_in(ch0, dim) && is_odd_in(ch1, dim)) ? get_cached_boundary_coefficient(ch0, ch1, dim) : 0.0
    elseif hierarchy_variant == :L2_H1
        return (is_odd(ch0) && is_odd(ch1)) ? get_cached_boundary_coefficient(ch0, ch1, dim) : 0.0
    elseif hierarchy_variant == :H1_L2
        return (is_even(ch0) && is_even(ch1)) ? get_cached_boundary_coefficient(ch0, ch1, dim) : 0.0
    end
    error("ohh no..")
end

function get_dissipative_boundary_coeffs(hierarchy_variant, deg_test, deg_trial)
    if deg_test == 0 && deg_trial == 0
        coeffs = (
            z=@SMatrix[
                get_dissipative_coeff(hierarchy_variant, CircularHarmonic(deg_test, 0), CircularHarmonic(deg_trial, 0), Dimensions.Z())
            ],
            x=@SMatrix[
                get_dissipative_coeff(hierarchy_variant, CircularHarmonic(deg_test, 0), CircularHarmonic(deg_trial, 0), Dimensions.X())
            ]
        )
    elseif deg_test == 0
        coeffs = (
            z=@SMatrix[
            get_dissipative_coeff(hierarchy_variant, CircularHarmonic(deg_test, 0), CircularHarmonic(deg_trial, 0), Dimensions.Z()) get_dissipative_coeff(hierarchy_variant, CircularHarmonic(deg_test, 0), CircularHarmonic(deg_trial, 1), Dimensions.Z())
    ],
            x=@SMatrix[
            get_dissipative_coeff(hierarchy_variant, CircularHarmonic(deg_test, 0), CircularHarmonic(deg_trial, 0), Dimensions.X()) get_dissipative_coeff(hierarchy_variant, CircularHarmonic(deg_test, 0), CircularHarmonic(deg_trial, 1), Dimensions.X())
    ]
        )
    elseif deg_trial == 0
        coeffs = (
            z=@SMatrix[
                get_dissipative_coeff(hierarchy_variant, CircularHarmonic(deg_test, 0), CircularHarmonic(deg_trial, 0), Dimensions.Z())
                get_dissipative_coeff(hierarchy_variant, CircularHarmonic(deg_test, 1), CircularHarmonic(deg_trial, 0), Dimensions.Z())
            ],
            x=@SMatrix[
                get_dissipative_coeff(hierarchy_variant, CircularHarmonic(deg_test, 0), CircularHarmonic(deg_trial, 0), Dimensions.X())
                get_dissipative_coeff(hierarchy_variant, CircularHarmonic(deg_test, 1), CircularHarmonic(deg_trial, 0), Dimensions.X())
            ]
        )
    else
        coeffs = (
            z=@SMatrix[
                get_dissipative_coeff(hierarchy_variant, CircularHarmonic(deg_test, 0), CircularHarmonic(deg_trial, 0), Dimensions.Z()) get_dissipative_coeff(hierarchy_variant, CircularHarmonic(deg_test, 0), CircularHarmonic(deg_trial, 1), Dimensions.Z())
                get_dissipative_coeff(hierarchy_variant, CircularHarmonic(deg_test, 1), CircularHarmonic(deg_trial, 0), Dimensions.Z()) get_dissipative_coeff(hierarchy_variant, CircularHarmonic(deg_test, 1), CircularHarmonic(deg_trial, 1), Dimensions.Z())
            ],
            x=@SMatrix[
                get_dissipative_coeff(hierarchy_variant, CircularHarmonic(deg_test, 0), CircularHarmonic(deg_trial, 0), Dimensions.X()) get_dissipative_coeff(hierarchy_variant, CircularHarmonic(deg_test, 0), CircularHarmonic(deg_trial, 1), Dimensions.X())
                get_dissipative_coeff(hierarchy_variant, CircularHarmonic(deg_test, 1), CircularHarmonic(deg_trial, 0), Dimensions.X()) get_dissipative_coeff(hierarchy_variant, CircularHarmonic(deg_test, 1), CircularHarmonic(deg_trial, 1), Dimensions.X())
            ]
        )
    end
    return coeffs
end

function assemble_dissipative_boundary_matrix_part(hierarchy_variant, spaces, bcs, deg_test, deg_trial, (Ω, dx, ΓdΓn))
    @assert deg_trial >= deg_test
    U, _ = spaces[deg_trial]
    _, V = spaces[deg_test]

    coeffs = get_dissipative_boundary_coeffs(hierarchy_variant, deg_test, deg_trial)
    D = spzeros(n_variables_part(spaces, deg_test), n_variables_part(spaces, deg_trial))
    if all(iszero.(coeffs.z)) && all(iszero.(coeffs.x))
        return D
    end

    for bc in bcs
        w = dissipative_weight(bc)
        iszero(w) && continue
        D += w*assemble_matrix(DissipativeBoundaryOperator(ΓdΓn[bc.bc].dΓ, ΓdΓn[bc.bc].n, coeffs), U, V)
    end
    return dropzeros!(D)
end

function assemble_dissipative_boundary_matrix(hierarchy_variant, spaces, bcs, gridap_args)
    N  = PN(spaces)
    # trial function i, test function j
    blocks = [
        (j < i) ? assemble_dissipative_boundary_matrix_part(hierarchy_variant, spaces, bcs, j, i, gridap_args) : 
        sparse(assemble_dissipative_boundary_matrix_part(hierarchy_variant, spaces, bcs, i, j, gridap_args)') # bc matrix is symmetric
        for i in 0:N, j in 0:N
    ]
    return hvcat(N+1, blocks...)
end

# SKEW SYMMETRIC BOUNDARY MATRIX
function get_skew_sym_boundary_coefficients(deg_test, deg_trial)
    return (
        z=@SMatrix[
            get_skew_sym_boundary_coefficient(CircularHarmonic(deg_test, 0), CircularHarmonic(deg_trial, 0), Dimensions.Z()) get_skew_sym_boundary_coefficient(CircularHarmonic(deg_test, 0), CircularHarmonic(deg_trial, 1), Dimensions.Z())
            get_skew_sym_boundary_coefficient(CircularHarmonic(deg_test, 1), CircularHarmonic(deg_trial, 0), Dimensions.Z()) get_skew_sym_boundary_coefficient(CircularHarmonic(deg_test, 1), CircularHarmonic(deg_trial, 1), Dimensions.Z())
        ],
        x=@SMatrix[
            get_skew_sym_boundary_coefficient(CircularHarmonic(deg_test, 0), CircularHarmonic(deg_trial, 0), Dimensions.X()) get_skew_sym_boundary_coefficient(CircularHarmonic(deg_test, 0), CircularHarmonic(deg_trial, 1), Dimensions.X())
            get_skew_sym_boundary_coefficient(CircularHarmonic(deg_test, 1), CircularHarmonic(deg_trial, 0), Dimensions.X()) get_skew_sym_boundary_coefficient(CircularHarmonic(deg_test, 1), CircularHarmonic(deg_trial, 1), Dimensions.X())
        ]
    )
end

struct SkewSymBoundaryOperator{VolMeasure,Normal} <: Function
    dΓ::VolMeasure
    n::Normal
    coeffs::@NamedTuple{z::SMatrix{2,2,Float64,4}, x::SMatrix{2,2,Float64,4}}
end

function (t::SkewSymBoundaryOperator)(u, v)
    coeffs_z = TensorValue(t.coeffs.z)
    coeffs_x = TensorValue(t.coeffs.x)
    ∫(val_z(t.n)*(dot(v, dot(coeffs_z, u)))+val_x(t.n)*(dot(v, dot(coeffs_x, u))))t.dΓ
end

function assemble_skew_symmetric_boundary_matrix_part(hierarchy_variant, deg, spaces, (Ω, dx, ΓdΓn))
    @assert hierarchy_variant == :L2_Hdiv_H1_H1
    # this assembles the skew-symm boundary matrix where the trial function is of degree deg and the test function is of degree deg + 1
    U, _ = spaces[deg]
    _, V = spaces[deg + 1]

    B = spzeros(n_variables_part(spaces, deg+1), n_variables_part(spaces, deg))
    deg == 0 && return B
    # deg >= 1
    coeffs = get_skew_sym_boundary_coefficients(deg + 1, deg)

    # @assert deg_to_space(v, deg) == :Hdiv || deg_to_space(v, deg) == :H1
    # @assert deg_to_spaces(v, deg)[2] == :H1
    for (_, ΓdΓn_) in ΓdΓn
        B += assemble_matrix(SkewSymBoundaryOperator(ΓdΓn_.dΓ, ΓdΓn_.n, coeffs), U, V)
    end
    return dropzeros!(B)
end

function assemble_skew_symmetric_boundary_matrix(hierarchy_variant, spaces, gridap_args)
    # this assembles the skew-symm boundary matrix where the trial function is of degree i, therefore the test function is of degree i + 1
    N  = PN(spaces)

    Bs = [assemble_skew_symmetric_boundary_matrix_part(hierarchy_variant, i, spaces, gridap_args) for i in 0:(N-1)]
    blocks = [
        (j == i+1) ? Bs[i+1] : 
        (j == i-1) ? -(Bs[j+1]') : 
            spzeros(n_variables_part(spaces, j), n_variables_part(spaces, i))
        for i in 0:N, j in 0:N
    ]
    return hvcat(N+1, blocks...)
end

function interpolable_deg(spaces, deg, u)
    range = n_variables_range(spaces, deg)
    u_ = @view(u[range])
    U, _ = spaces[deg]
    return interpolable(FEFunction(U, u_))
end

function interpolable_deg(spaces, (deg, ord)::Tuple{Int, Int}, u)
    range = n_variables_range(spaces, deg)
    u_ = @view(u[range])
    U, _ = spaces[deg]
    return interpolable(FEFunction(U, u_)[ord])
end


function assemble_boundary_matrix(hierarchy_variant, bcs, spaces, gridap_args)
    if hierarchy_variant != :L2_Hdiv_H1_H1 && hierarchy_variant != :L2_Hdiv_Q
        any(!(bc isa Inflow) for bc in bcs) && error("only inflow!")
        return assemble_dissipative_boundary_matrix(hierarchy_variant, spaces, bcs, gridap_args)
    elseif hierarchy_variant == :L2_Hdiv_Q
        return assemble_dissipative_boundary_matrix(hierarchy_variant, spaces, bcs, gridap_args)
    elseif hierarchy_variant == :L2_Hdiv_H1_H1
        S = assemble_skew_symmetric_boundary_matrix(hierarchy_variant, spaces, gridap_args)
        D = assemble_dissipative_boundary_matrix(hierarchy_variant, spaces, bcs, gridap_args)
        return D + S
    end
end
