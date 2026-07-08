variable "project_name" {
  default = "fraud-detection"
}

variable "environment" {
  default = "dev"
  validation {
    condition     = contains(["dev", "staging", "production"], var.environment)
    error_message = "Must be dev, staging, or production."
  }
}

variable "deployment_mode" {
  default = "local"
  validation {
    condition     = contains(["local", "aws"], var.deployment_mode)
    error_message = "Must be local or aws."
  }
}

variable "aws_region" { default = "us-east-1" }
variable "vpc_cidr" { default = "10.0.0.0/16" }
variable "public_subnet_cidrs" { default = ["10.0.1.0/24", "10.0.2.0/24"] }
variable "private_subnet_cidrs" { default = ["10.0.10.0/24", "10.0.20.0/24"] }
variable "ec2_instance_type" { default = "t3.medium" }
variable "ec2_key_name" { default = "" }
variable "db_instance_class" { default = "db.t3.micro" }
variable "db_name" { default = "fraud_detection_db" }
variable "db_username" {
  default   = "postgres"
  sensitive = true
}

variable "db_password" {
  default   = "ChangeMe123!Secure"
  sensitive = true
}
variable "redis_node_type" { default = "cache.t3.micro" }
variable "app_port_api" { default = 8000 }
variable "app_port_dashboard" { default = 8501 }
variable "app_port_prometheus" { default = 9090 }
variable "app_port_grafana" { default = 3000 }
variable "api_key" {
  default   = "dev-api-key"
  sensitive = true
}

variable "secret_key" {
  default   = "change-me"
  sensitive = true
}
variable "docker_registry" { default = "ghcr.io" }
variable "docker_image_tag" { default = "latest" }
variable "github_username" { default = "yourusername" }

variable "common_tags" {
  default = { Project = "fraud-detection", ManagedBy = "terraform" }
}
