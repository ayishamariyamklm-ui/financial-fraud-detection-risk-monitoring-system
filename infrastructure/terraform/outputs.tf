output "deployment_mode" { value = var.deployment_mode }
output "environment" { value = var.environment }

output "local_urls" {
  value = local.is_local ? {
    api       = "http://localhost:${var.app_port_api}"
    dashboard = "http://localhost:${var.app_port_dashboard}"
    docs      = "http://localhost:${var.app_port_api}/docs"
  } : null
}

output "aws_public_ip" {
  value = local.is_aws ? aws_eip.app[0].public_ip : null
}

output "aws_urls" {
  value = local.is_aws ? {
    api       = "http://${aws_eip.app[0].public_ip}:${var.app_port_api}"
    dashboard = "http://${aws_eip.app[0].public_ip}:${var.app_port_dashboard}"
    docs      = "http://${aws_eip.app[0].public_ip}:${var.app_port_api}/docs"
  } : null
}

output "aws_rds_endpoint" {
  value = local.is_aws ? aws_db_instance.pg[0].endpoint : null
}

output "summary" {
  value = <<-EOT
    Project:     ${var.project_name}
    Environment: ${var.environment}
    Mode:        ${var.deployment_mode}
  EOT
}
