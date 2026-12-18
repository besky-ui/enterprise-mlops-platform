output "namespace" {
  value = local.namespace
}

output "deployment" {
  value = "ai4i-api"
}

output "service" {
  value = "ai4i-api"
}

output "replicas" {
  value = var.replicas
}

output "image" {
  value = var.image
}

output "local_endpoint" {
  description = "Requires an active kubectl port-forward."
  value       = "http://127.0.0.1:8000"
}
