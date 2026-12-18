locals {
  namespace = "enterprise-mlops"
  labels = {
    app       = "ai4i-inference"
    component = "serving"
  }
}

# Bootstrap creates the dedicated namespace and key before Terraform runs.
# The secret is referenced by name, NOT managed or read by Terraform.
resource "kubernetes_deployment_v1" "api" {
  metadata {
    name      = "ai4i-api"
    namespace = local.namespace
    labels    = local.labels
  }

  wait_for_rollout = true

  spec {
    replicas = var.replicas

    selector {
      match_labels = local.labels
    }

    strategy {
      type = "RollingUpdate"
      rolling_update {
        max_surge       = "1"
        max_unavailable = "0"
      }
    }

    template {
      metadata {
        labels = local.labels
      }

      spec {
        automount_service_account_token  = false
        termination_grace_period_seconds = 15

        security_context {
          run_as_non_root = true
          run_as_user     = 10001
          run_as_group    = 10001
          fs_group        = 10001
          seccomp_profile {
            type = "RuntimeDefault"
          }
        }

        container {
          name              = "api"
          image             = var.image
          image_pull_policy = "Never"

          port {
            name           = "http"
            container_port = 8000
          }

          env {
            name = "MLOPS_API_KEY"
            value_from {
              secret_key_ref {
                name = "mlops-api-key"
                key  = "MLOPS_API_KEY"
              }
            }
          }

          resources {
            requests = {
              cpu    = "200m"
              memory = "256Mi"
            }
            limits = {
              cpu    = "2"
              memory = "1Gi"
            }
          }

          security_context {
            allow_privilege_escalation = false
            read_only_root_filesystem  = true
            capabilities {
              drop = ["ALL"]
            }
          }

          volume_mount {
            name       = "tmp"
            mount_path = "/tmp"
          }

          startup_probe {
            http_get {
              path = "/health"
              port = "http"
            }
            period_seconds    = 3
            timeout_seconds   = 2
            failure_threshold = 40
          }

          readiness_probe {
            http_get {
              path = "/health"
              port = "http"
            }
            period_seconds    = 5
            timeout_seconds   = 2
            failure_threshold = 3
          }

          liveness_probe {
            http_get {
              path = "/health"
              port = "http"
            }
            period_seconds    = 10
            timeout_seconds   = 2
            failure_threshold = 3
          }
        }

        volume {
          name = "tmp"
          empty_dir {
            medium     = "Memory"
            size_limit = "128Mi"
          }
        }
      }
    }
  }

  timeouts {
    create = "8m"
    update = "8m"
    delete = "5m"
  }
}

resource "kubernetes_service_v1" "api" {
  metadata {
    name      = "ai4i-api"
    namespace = local.namespace
    labels    = local.labels
  }

  spec {
    selector = local.labels
    type     = "ClusterIP"
    port {
      name        = "http"
      port        = 8000
      target_port = "http"
    }
  }
}
