function get_half_face_normal(G, cell, face, normals, areas)
    if G.faces.neighbors[face][2] == cell
        sgn = -1
    else
        sgn = 1
    end
    return sgn * normals[face] * areas[face]
end

function half_face_permeability(G, K, cell, face, multipliers)
    permeability = K[cell]
    if !isnothing(multipliers)
        side = ifelse(G.faces.neighbors[face][1] == cell, 1, 2)
        permeability *= multipliers[side, face]
    end
    return permeability
end

function ntpfa_decompose_half_face(G::UnstructuredMesh{D}, cell, face, K, cell_centroids, face_centroids, normals, areas, bnd_face_centroids, bnd_normals, bnd_areas, closed_faces = nothing, face_multipliers = nothing, half_face_multipliers = nothing, boundary_multipliers = nothing) where {D}
    # Vector we are going to decompose
    normal = get_half_face_normal(G, cell, face, normals, areas)
    AKn = half_face_permeability(G, K, cell, face, half_face_multipliers) * normal
    # Get local set of HAPs + weights
    cells = Int[]
    weights = Tuple{Float64, Float64}[]
    points = SVector{D, Float64}[]
    K_self = K[cell]
    x_self = cell_centroids[cell]
    for f in G.faces.cells_to_faces[cell]
        # A topological connection without area supplies no pressure sample.
        iszero(areas[f]) && continue
        l, r = G.faces.neighbors[f]
        # Don't use left and right, use cell and other.
        if l == cell
            other = r
            sgn = 1.0
        else
            other = l
            sgn = -1.0
        end
        x_f = face_centroids[f]
        n_f = sgn * normals[f]
        K_self_face = half_face_permeability(G, K, cell, f, half_face_multipliers)
        K_other = half_face_permeability(G, K, other, f, half_face_multipliers)
        zero_half = !isnothing(half_face_multipliers) && any(iszero, view(half_face_multipliers, :, f))
        if (!isnothing(closed_faces) && closed_faces[f]) || zero_half
            hp = find_no_flow_point(K_self_face, x_self, x_f, n_f)
            isnothing(hp) && continue
            other = cell
            w = (0.5, 0.5)
        else
            x_other = cell_centroids[other]
            multiplier = 1.0
            if !isnothing(face_multipliers) && !ismissing(face_multipliers[f])
                multiplier = face_multipliers[f]
            end
            hp, w = find_harmonic_average_point(K_self_face, x_self, K_other, x_other, x_f, n_f; multiplier = multiplier)
        end
        # @info "Harmonic point found" hp w
        push!(cells, other)
        push!(points, hp)
        push!(weights, w)
    end
    for bf in G.boundary_faces.cells_to_faces[cell]
        iszero(bnd_areas[bf]) && continue
        K_boundary = K_self
        if !isnothing(boundary_multipliers)
            K_boundary *= boundary_multipliers[bf]
        end
        hp = find_no_flow_point(K_boundary, x_self, bnd_face_centroids[bf], bnd_normals[bf])
        isnothing(hp) && continue
        push!(cells, cell)
        push!(points, hp)
        push!(weights, (0.5, 0.5))
    end
    # Next, figure out which ones we are going to keep.
    x_t = cell_centroids[cell]

    trip, trip_w = find_minimizing_basis(x_t, AKn, points, throw = false)
    if any(isequal(0), trip)
        out = nothing
    else
        l_r = NFVM.reconstruct_l(trip, trip_w, x_t, points)
        # @assert norm(l_r - AKn)/norm(AKn) < 1e-8 "Mismatch in reconstruction, $l_r != $AKn"

        active_weights = map(x -> weights[x], trip)
        other_cells = map(x -> cells[x], trip)
        other_cells_weights = map(last, active_weights)
        has_connection = any(eachindex(trip_w)) do i
            return other_cells[i] != cell && trip_w[i] * other_cells_weights[i] > 0
        end
        # A basis made only from no-flow points cannot resolve an open face.
        has_connection || return nothing
        out = (
            self = cell,
            self_weights = map(first, active_weights), # Weights for self
            other_cells_weights = other_cells_weights, # Weights for other cells
            other_cells = other_cells, # Other cell for each HAP
            harmonic_average_points = map(x -> points[x], trip),
            triplet_weights = trip_w,
            Kn = AKn,
        )
    end
    return out
end

function remainder_trans(decomp, l, r, sgn = 1)
    out = Tuple{Int, Float64}[]
    for (i, c) in enumerate(decomp.other_cells)
        if c != l && c != r
            tw_i = decomp.triplet_weights[i]
            cw_i = decomp.other_cells_weights[i]
            w_i = sgn * tw_i * cw_i
            if !iszero(w_i)
                push!(out, (c, w_i))
            end
        end
    end
    return out
end

function two_point_trans(decomp, cell)
    T = 0.0
    for (i, c) in enumerate(decomp.other_cells)
        weight = decomp.triplet_weights[i] * decomp.other_cells_weights[i]
        if decomp.self == cell
            if c != cell
                T -= weight
            end
        elseif c == cell
            T += weight
        end
    end
    return T
end

function NFVMLinearDiscretization(t_tpfa::Real; left, right)
    # Fallback constructor - essentially just a two-point flux with extra steps.
    t_r = t_tpfa
    t_l = -t_tpfa
    t_mpfa = Tuple{Int, typeof(t_tpfa)}[]
    return NFVMLinearDiscretization(left, right, t_l, t_r, t_mpfa)
end

function NFVMLinearDiscretization(decomp; left, right, multiplier = 1.0)
    t_l = two_point_trans(decomp, left)
    t_r = two_point_trans(decomp, right)

    # Form pressure differences directly: subtracting the total basis weight
    # loses weak connections when large no-flow terms cancel on the diagonal.
    sgn = ifelse(decomp.self == left, 1, -1)
    sgn *= multiplier
    t_mpfa = remainder_trans(decomp, left, right, sgn)
    t_l *= sgn
    t_r *= sgn

    return NFVMLinearDiscretization(left, right, t_l, t_r, t_mpfa)
end

function Jutul.discretization_stencil(d::NFVMLinearDiscretization, ::Cells)
    (; left, right, T_left, T_right) = d
    t_mpfa = d.mpfa

    cells = Int[left, right]
    for (c, trans) in t_mpfa
        push!(cells, c)
    end
    unique!(cells)
    return cells
end

function Jutul.subdiscretization(d::NFVMLinearDiscretization{T}, subg, mapper::Jutul.FiniteVolumeGlobalMap, face) where {T}
    (; left, right, T_left, T_right) = d
    t_mpfa = d.mpfa
    t_mpfa_new = Tuple{Int, T}[]
    for tm in t_mpfa
        c, trans = tm
        # The complete stencil is needed to preserve the flux balance.
        new_c = Jutul.local_cell(c, mapper)
        push!(t_mpfa_new, (new_c, trans))
    end
    l_new = Jutul.local_cell(left, mapper)
    r_new = Jutul.local_cell(right, mapper)
    return NFVMLinearDiscretization(
        l_new,
        r_new,
        T_left,
        T_right,
        t_mpfa_new
    )
end

function Jutul.subdiscretization(d::NFVMNonLinearDiscretization, subg, mapper::Jutul.FiniteVolumeGlobalMap, face)
    left = Jutul.subdiscretization(d.ft_left, subg, mapper, face)
    right = Jutul.subdiscretization(d.ft_right, subg, mapper, face)
    return NFVMNonLinearDiscretization(left, right; scheme = d.scheme)
end

"""
    ntpfa_decompose_faces(mesh, permeability, scheme = :avgmpfa; kwarg...)

Construct multipoint face fluxes. Optional `half_face_multipliers` has size
`(2, number_of_faces(mesh))` and scales the conductivity of each neighboring
cell before harmonic reconstruction. `boundary_multipliers` similarly scales
the conductivity at each boundary face. `decomposition_multipliers` supplies
separate interface conductance modifiers. Any supplied `tpfa_trans` fallback
must already include both the bulk and interface modifiers.
"""
function ntpfa_decompose_faces(
        G::UnstructuredMesh{D}, perm, scheme::Symbol = :avgmpfa;
        faces = 1:number_of_faces(G),
        tpfa_trans = missing,
        decomposition_multipliers = nothing,
        half_face_multipliers = nothing,
        boundary_multipliers = nothing,
        geometry = tpfv_geometry(G),
        extra_out = false
    ) where {D}
    geo = geometry
    areas = geo.areas
    Vec_t = SVector{D, Float64}
    possible_schemes = (:mpfa, :avgmpfa, :wavgmpfa, :ntpfa, :nmpfa, :test_tpfa)
    scheme in possible_schemes || throw(ArgumentError("Scheme must be one of $possible_schemes, was :$scheme"))

    normals = reinterpret(Vec_t, convert(Matrix{Float64}, geo.normals))
    cell_centroids = reinterpret(Vec_t, convert(Matrix{Float64}, geo.cell_centroids))
    face_centroids = reinterpret(Vec_t, convert(Matrix{Float64}, geo.face_centroids))

    bnd_normals = reinterpret(Vec_t, convert(Matrix{Float64}, geo.boundary_normals))
    bnd_areas = geo.boundary_areas
    bnd_face_centroids = reinterpret(Vec_t, convert(Matrix{Float64}, geo.boundary_centroids))

    if perm isa AbstractMatrix
        K = SMatrix{D, D, Float64, D * D}[]
        for i in axes(perm, 2)
            push!(K, Jutul.expand_perm(perm[:, i], Val(D)))
        end
    else
        perm::AbstractVector
        K = perm
    end

    nf = number_of_faces(G)
    if !isnothing(half_face_multipliers)
        @assert size(half_face_multipliers) == (2, nf)
    end
    if !isnothing(boundary_multipliers)
        @assert length(boundary_multipliers) == length(bnd_areas)
    end
    # Half-face multipliers scale the bulk conductivity before constructing HAPs.
    # Decomposition multipliers instead represent resistance at the interface.
    # A sealed face must be a no-flow boundary in every adjacent stencil.
    closed_faces = falses(nf)
    if !isnothing(decomposition_multipliers)
        for f in 1:nf
            multiplier = decomposition_multipliers[f]
            if ismissing(multiplier)
                closed_faces[f] = !ismissing(tpfa_trans) && iszero(tpfa_trans[f])
            else
                closed_faces[f] = iszero(multiplier)
            end
        end
    end
    function ntpfa_trans_for_face(f)
        @assert f <= nf && f > 0 "Face $f not in range 1:$nf"
        l, r = G.faces.neighbors[f]
        zero_half = !isnothing(half_face_multipliers) && any(iszero, view(half_face_multipliers, :, f))
        if closed_faces[f] || iszero(areas[f]) || zero_half
            left_decompose = right_decompose = nothing
        else
            left_decompose = ntpfa_decompose_half_face(G, l, f, K, cell_centroids, face_centroids, normals, areas, bnd_face_centroids, bnd_normals, bnd_areas, closed_faces, decomposition_multipliers, half_face_multipliers, boundary_multipliers)
            right_decompose = ntpfa_decompose_half_face(G, r, f, K, cell_centroids, face_centroids, normals, areas, bnd_face_centroids, bnd_normals, bnd_areas, closed_faces, decomposition_multipliers, half_face_multipliers, boundary_multipliers)
        end
        multiplier = 1.0
        if !isnothing(decomposition_multipliers)
            multiplier = decomposition_multipliers[f]
        end
        if isnothing(left_decompose) || isnothing(right_decompose) || scheme == :test_tpfa || ismissing(multiplier)
            # A branch for handling fallback to TPFA scheme if something has
            # gone wrong in the decomposition.
            if ismissing(tpfa_trans)
                (closed_faces[f] || iszero(areas[f]) || zero_half) || error("Unable to use fallback transmissibility if tpfa_trans keyword argument is defaulted.")
                T_fallback = 0.0
            else
                T_fallback = tpfa_trans[f]
                if closed_faces[f]
                    T_fallback = zero(T_fallback)
                end
            end
            l_trans = NFVMLinearDiscretization(T_fallback, left = l, right = r)
            r_trans = NFVMLinearDiscretization(T_fallback, left = l, right = r)
        else
            # Fallback transmissibilities already contain the face modifiers.
            if 0 < multiplier < 1
                # Reduced conductance is already included in the HAP weights.
                multiplier = one(multiplier)
            end
            l_trans = NFVMLinearDiscretization(left_decompose; left = l, right = r, multiplier = multiplier)
            r_trans = NFVMLinearDiscretization(right_decompose; left = l, right = r, multiplier = multiplier)
        end
        if scheme in (:avgmpfa, :wavgmpfa, :mpfa, :test_tpfa)
            weighting = ifelse(scheme == :wavgmpfa, :transmissibility, :arithmetic)
            disc = merge_to_avgmpfa(l_trans, r_trans; weighting = weighting)
        else
            disc = NFVMNonLinearDiscretization(l_trans, r_trans, scheme)
        end
        if extra_out
            out = (disc, left_decompose, right_decompose)
        else
            out = disc
        end
        return out
    end
    disc = map(ntpfa_trans_for_face, faces)
    return disc
end
