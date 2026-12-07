function find_harmonic_average_point(K_1, x_1, K_2, x_2, x_f, n_f; multiplier = 1.0)
    @assert length(x_1) == length(x_2) == length(n_f) == length(x_f)

    λ_1, γ_1 = compute_coefficients(K_1, n_f)
    y_1, d_1 = project_point_to_plane(x_1, x_f, n_f)

    λ_2, γ_2 = compute_coefficients(K_2, n_f)
    y_2, d_2 = project_point_to_plane(x_2, x_f, n_f)

    w_1 = λ_1 * d_2
    w_2 = λ_2 * d_1
    w_t = w_1 + w_2
    if 0 < multiplier < 1 && λ_1 > 0 && λ_2 > 0
        # A reduced conductance adds series resistance at the interface.
        # Its two pressure traces differ, so each half-face needs its own HAP.
        # With s_i = d_i/λ_i, the added resistance is
        # (1/multiplier - 1)*(s_1 + s_2).
        other_weight = multiplier * w_2 / w_t
        self_weight = 1 - other_weight
        avg_pt = self_weight * y_1 + other_weight * y_2 +
            (d_1 / λ_1) * self_weight * γ_1 - (d_2 / λ_2) * other_weight * γ_2
        return (avg_pt, (self_weight, other_weight))
    end
    avg_pt = (w_1 * y_1 + w_2 * y_2 + d_1 * d_2 * (γ_1 - γ_2)) / w_t
    return (avg_pt, (w_1 / w_t, w_2 / w_t))
end

function find_no_flow_point(K, center, face_center, normal)
    # Zero normal flux makes pressure constant along the co-normal K*n.
    direction = K * normal
    normal_permeability = dot(normal, direction)
    if iszero(normal_permeability) || !isfinite(normal_permeability)
        return nothing
    end
    distance = dot(face_center - center, normal)
    return center + (distance / normal_permeability) * direction
end

function compute_coefficients(K, n)
    λ = n' * K * n
    γ = K * n - λ * n
    return (λ, γ)
end

function project_point_to_plane(pt, pt_on_plane, plane_normal)
    # point_on_plane = pt - cross(dot(normal, pt - pt_plane), normal)
    # dist_to_plane = norm(pt - point_on_plane, 2)
    dist_to_plane = dot(pt_on_plane - pt, plane_normal)
    pt_projected_onto_plane = pt + dist_to_plane * plane_normal
    return (pt_projected_onto_plane, abs(dist_to_plane))
end
