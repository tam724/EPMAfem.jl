include(joinpath(@__DIR__, "../ladder_full_impl.jl"))
include(joinpath(@__DIR__, "../scripts/grid_gen.jl"))

# grid_gen_2D((-1.5, 1.5, -1.5, 1.5); min_res=0.8, max_res=0.08, filepath=joinpath(@__DIR__, "msh_0.msh"))
# grid_gen_2D((-1.5, 1.5, -1.5, 1.5); min_res=0.4, max_res=0.04, filepath=joinpath(@__DIR__, "msh_1.msh"))
# grid_gen_2D((-1.5, 1.5, -1.5, 1.5); min_res=0.2, max_res=0.02, filepath=joinpath(@__DIR__, "msh_2.msh"))
# grid_gen_2D((-1.5, 1.5, -1.5, 1.5); min_res=0.1, max_res=0.01, filepath=joinpath(@__DIR__, "msh_3.msh"))
# grid_gen_2D((-1.5, 1.5, -1.5, 1.5); min_res=0.05, max_res=0.005, filepath=joinpath(@__DIR__, "msh_4.msh"))
# grid_gen_2D((-1.5, 1.5, -1.5, 1.5), min_res=1, max_res=1, filepath="/tmp/tmp_msh.msh")

# model = CartesianDiscreteModel((-1.5, 1.5, -1.5, 1.5), (80, 80); isperiodic=(true, true))

n_cells = [16, 32, 64, 128, 256]

results = Dict()
bcs = [Inflow(:left, x -> 0.0), Inflow(:right, x -> 0.0), Inflow(:bottom, x -> 0.0), Inflow(:top, x -> 0.0)]
rhs_angle = π/4
rhs_pos = (z=-1/sqrt(2), x=3/2 - 1/sqrt(2))
for hierarchy_variant in [:H1_L2, :L2_H1, :L2_Hdiv_H1_H1, :L2_Hdiv_Q]
    for N in [11, 31, 51, 71]
        for msh_id in [0, 1, 2, 3, 4]
            for N_t in [299, 499]
                @show (hierarchy_variant, N, msh_id, N_t)
                # model = DiscreteModelFromFile(joinpath(@__DIR__, "msh_$(msh_id).msh"))
                model = CartesianDiscreteModel((-1.5, 1.5, -1.5, 1.5), (n_cells[msh_id + 1], n_cells[msh_id + 1]))
                spaces, gridap_args = gridap_setup(model, hierarchy_variant, bcs, N, 0)

                M = assemble_mass_matrix(spaces, gridap_args)
                B = assemble_transport_matrix(hierarchy_variant, spaces, gridap_args)
                D = assemble_boundary_matrix(hierarchy_variant, bcs, spaces, gridap_args)
                X_tr = B + D

                dx = gridap_args[2]
                gaussian(x; σ=0.1, μ=(z=0.0, x=0.0)) = sqrt(2π)/(2π*σ^2)*exp(-1/(2σ^2)*((x[1]-μ.z)^2 + (x[2]-μ.x)^2))
                gaussian(; σ=0.1, μ=(z=0.0, x=0.0)) = x -> gaussian(x; σ=σ, μ=μ)

                u = zeros(n_variables(spaces))
                b = let
                    b = zeros(n_variables(spaces))
                    for i in 0:PN(spaces)
                        # Mi = assemble_mass_matrix_part(spaces[i], gridap_args)
                        if i == 0
                            vali = CircularHarmonic(0, 0)(VectorValue(cos(rhs_angle), sin(rhs_angle)))
                            bi = assemble_vector(v -> ∫(gaussian(μ=rhs_pos) * v * vali)dx, spaces[i].V)
                        else
                            vali0 = CircularHarmonic(i, 0)(VectorValue(cos(rhs_angle), sin(rhs_angle)))
                            vali1 = CircularHarmonic(i, 1)(VectorValue(cos(rhs_angle), sin(rhs_angle)))
                            bi = assemble_vector(v -> ∫(gaussian(μ=rhs_pos) * val0(v) * vali0 + gaussian(μ=rhs_pos) * val1(v) * vali1)dx, spaces[i].V)
                        end
                        b[n_variables_range(spaces, i)] .= bi
                    end
                    b
                end

                Δt = 1.0 / N_t
                # implicit midpoint
                A = (M/Δt + X_tr/2);
                C = (M/Δt - X_tr/2);

                solver = MKLPardisoSolver()

                set_phase!(solver, Pardiso.ANALYSIS_NUM_FACT)
                fix_iparm!(solver, :N)
                Pardiso.pardiso(solver, u, A, u)

                for i in 1:2*N_t # N_t*2
                    rhs = C*u + b

                    set_phase!(solver, Pardiso.SOLVE_ITERATIVE_REFINE)
                    fix_iparm!(solver, :N)
                    Pardiso.pardiso(solver, u, A, rhs)
                    if norm(A*u-rhs)/norm(rhs) > 1e-10
                        @error "error too large"
                    end
                end
                    
                set_phase!(solver, Pardiso.RELEASE_ALL)
                Pardiso.pardiso(solver)

                results[(hierarchy_variant, N, msh_id, N_t)] = copy(u)
                serialize(joinpath(@__DIR__, "results_cartesian.jls"), results)
            end
        end
    end
end

function ray_int(pos, init_pos, init_angle; σ=0.1, A = 1/(2π*σ^2))
    ωz, ωx = cos(init_angle), sin(init_angle)
    dz, dx = pos.z - init_pos.z, pos.x - init_pos.x
    a = dz*ωz + dx*ωx              # distance along the ray
    h = dz*ωx - dx*ωz              # perpendicular distance
    A * σ * sqrt(π/2) * exp(-h^2/(2σ^2)) * (1 + erf(a/(sqrt(2)*σ)))
end

results = deserialize(joinpath(@__DIR__, "results.jls"))
results_71 = deserialize(joinpath(@__DIR__, "results_ch71.jls"))
results = merge(results, results_71)

rel_L2_errors = Dict()
for (hierarchy_variant, NN, mesh_id, N_t) in keys(results)
    u = results[(hierarchy_variant, NN, mesh_id, N_t)]
    model = DiscreteModelFromFile(joinpath(@__DIR__, "msh_$(mesh_id).msh"))
    spaces, gridap_args = gridap_setup(model, hierarchy_variant, bcs, NN, 0)

    for (l, m) in [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1)]
        f = interpolable_deg(spaces, l, u).interp.uh
        if l != 0
            if m == 0
                f = dot(VectorValue(1.0, 0.0), f)
            else
                f = dot(VectorValue(0.0, 1.0), f)
            end
        end
        val = CircularHarmonic(l, m)(VectorValue(cos(rhs_angle), sin(rhs_angle)))
        Ω = gridap_args[1]
        dx = Measure(Ω, 12)
        f_exact(x) = sqrt(2π)*val*ray_int((z=x[1], x=x[2]), rhs_pos, rhs_angle)
        L2_error = sqrt(sum(∫((f_exact - f)*(f_exact - f))dx))
        rel_L2_error = L2_error / sqrt(sum(∫(x -> f_exact(x)*f_exact(x))dx))
        rel_L2_errors[(l, m, hierarchy_variant, NN, mesh_id, N_t)] = rel_L2_error
        @show L2_error, rel_L2_error
    end
end

num_grid_cells = Dict()
for mesh_id in 0:4
    model = DiscreteModelFromFile(joinpath(@__DIR__, "msh_$(mesh_id).msh"))
    num_grid_cells[mesh_id] = num_cells(model)
end

begin
    N_t = 299
    for (l, m) in [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (10, 0), (10, 1)]
        plot()
        for (ls, NN) in ([(:dot, 11), (:dash, 31), (:solid, 51), (:dashdot, 71)])
            plot!([num_grid_cells[mesh_id] for mesh_id in 0:4], [rel_L2_errors[(l, m, :L2_H1, NN, mesh_id, N_t)] for mesh_id in 0:4], yaxis=:log, color=1, ls=ls, label=nothing, marker=:o)
            plot!([num_grid_cells[mesh_id] for mesh_id in 0:4], [rel_L2_errors[(l, m, :H1_L2, NN, mesh_id, N_t)] for mesh_id in 0:4], yaxis=:log, color=2, ls=ls, label=nothing, marker=:o)
            plot!([num_grid_cells[mesh_id] for mesh_id in 0:4], [rel_L2_errors[(l, m, :L2_Hdiv_H1_H1, NN, mesh_id, N_t)] for mesh_id in 0:4], yaxis=:log, color=3, ls=ls, label=nothing, marker=:o)
        end
        title!(L"l=%$(l), m=%$(m)")
        plot!([num_grid_cells[0], num_grid_cells[4]], N -> 1e1/sqrt(N), color=:gray, label=nothing, ls=:dash, alpha=0.3)
        annotate!(5e3, 0.2, Plots.text(L"O(1/\sqrt{N})", :gray, 8))
        plot!([], [], color=1, label=L"L^2\!-\!H^1", marker=:o)
        plot!([], [], color=:gray, ls=:dot, label=L"P_{11}")
        plot!([], [], color=2, label=L"H^1\!-\!L^2", marker=:o)
        plot!([], [], color=:gray, ls=:dash, label=L"P_{31}")
        plot!([], [], color=3, label=L"L^2\!-\!H(\textrm{div})\!-\!H^1", marker=:o)
        plot!([], [], color=:gray, ls=:solid, label=L"P_{51}")
        plot!([], [], color=:gray, ls=:dashdot, label=L"P_{71}")
        ylabel!(L"relative $L^2$ errors")
        xlabel!("number of grid cells")
        plot!(size=(400, 300), dpi=1000, fontfamily="Computer Modern", legend=:bottomleft, xaxis=:log, legend_columns=2)
        savefig(joinpath(@__DIR__, "temp/relative_L2_errors_$(l)_$(m).svg"))
    end
end

begin
    for (hierarchy_variant, NN, mesh_id, N_t) in keys(results)
        if N_t == 299 continue end
        if NN != 71 continue end
        u = results[(hierarchy_variant, NN, mesh_id, 499)]
        model = DiscreteModelFromFile(joinpath(@__DIR__, "msh_$(mesh_id).msh"))
        spaces, gridap_args = gridap_setup(model, hierarchy_variant, bcs, NN, 0)
        f = interpolable_deg(spaces, 0, u)
        heatmap(-1.5:0.001:1.5, -1.5:0.001:1.5, (x, y) -> sqrt(2π)*f(VectorValue(x, y))[1], aspect_ratio=:equal, cmap=:jet, clims=(-2.6, 11.1))
        plot!(size=(400, 300), dpi=1000, xlims=(-1.5, 1.5), ylims=(-1.5, 1.5), fontfamily="Computer Modern")
        savefig(joinpath(@__DIR__, "vacuum_solutions/solution_$(hierarchy_variant)_$(NN)_$(mesh_id).png"))
    end
end
