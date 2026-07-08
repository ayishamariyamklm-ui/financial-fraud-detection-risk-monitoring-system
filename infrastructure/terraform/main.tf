terraform {
  required_version = ">= 1.5.0"
  required_providers {
    docker = {
      source  = "kreuzwerker/docker"
      version = "~> 3.0"
    }
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.5"
    }
  }
}

locals {
  prefix   = "${var.project_name}-${var.environment}"
  is_local = var.deployment_mode == "local"
  is_aws   = var.deployment_mode == "aws"
  tags     = merge(var.common_tags, { Environment = var.environment })
}

provider "docker" {}

provider "aws" {
  region = var.aws_region
  default_tags {
    tags = local.tags
  }
}

resource "random_id" "suffix" {
  byte_length = 4
}

# ==================== LOCAL (DOCKER) ====================

resource "docker_network" "net" {
  count = local.is_local ? 1 : 0
  name  = "${local.prefix}-network"
}

resource "docker_volume" "pg" {
  count = local.is_local ? 1 : 0
  name  = "${local.prefix}-pg"
}

resource "docker_volume" "redis" {
  count = local.is_local ? 1 : 0
  name  = "${local.prefix}-redis"
}

resource "docker_image" "pg" {
  count        = local.is_local ? 1 : 0
  name         = "postgres:16-alpine"
  keep_locally = true
}

resource "docker_container" "pg" {
  count = local.is_local ? 1 : 0
  name  = "${local.prefix}-postgres"
  image = docker_image.pg[0].image_id
  env = [
    "POSTGRES_USER=${var.db_username}",
    "POSTGRES_PASSWORD=${var.db_password}",
    "POSTGRES_DB=${var.db_name}",
  ]

  ports {
    internal = 5432
    external = 5432
  }

  volumes {
    volume_name    = docker_volume.pg[0].name
    container_path = "/var/lib/postgresql/data"
  }

  networks_advanced {
    name = docker_network.net[0].name
  }

  restart = "unless-stopped"
}

resource "docker_image" "redis" {
  count        = local.is_local ? 1 : 0
  name         = "redis:7-alpine"
  keep_locally = true
}

resource "docker_container" "redis" {
  count = local.is_local ? 1 : 0
  name  = "${local.prefix}-redis"
  image = docker_image.redis[0].image_id

  ports {
    internal = 6379
    external = 6379
  }

  volumes {
    volume_name    = docker_volume.redis[0].name
    container_path = "/data"
  }

  networks_advanced {
    name = docker_network.net[0].name
  }

  restart = "unless-stopped"
}

# ==================== AWS ====================

data "aws_availability_zones" "az" {
  count = local.is_aws ? 1 : 0
  state = "available"
}

data "aws_ami" "al2023" {
  count       = local.is_aws ? 1 : 0
  most_recent = true
  owners      = ["amazon"]

  filter {
    name   = "name"
    values = ["al2023-ami-*-x86_64"]
  }
}

resource "aws_vpc" "main" {
  count                = local.is_aws ? 1 : 0
  cidr_block           = var.vpc_cidr
  enable_dns_hostnames = true
  enable_dns_support   = true

  tags = {
    Name = "${local.prefix}-vpc"
  }
}

resource "aws_internet_gateway" "igw" {
  count  = local.is_aws ? 1 : 0
  vpc_id = aws_vpc.main[0].id

  tags = {
    Name = "${local.prefix}-igw"
  }
}

resource "aws_subnet" "public" {
  count = local.is_aws ? length(var.public_subnet_cidrs) : 0
  vpc_id = aws_vpc.main[0].id
  cidr_block = var.public_subnet_cidrs[count.index]
  availability_zone = data.aws_availability_zones.az[0].names[count.index]
  map_public_ip_on_launch = true
}

resource "aws_subnet" "private" {
  count = local.is_aws ? length(var.private_subnet_cidrs) : 0
  vpc_id = aws_vpc.main[0].id
  cidr_block = var.private_subnet_cidrs[count.index]
  availability_zone = data.aws_availability_zones.az[0].names[count.index]
}

resource "aws_route_table" "public" {
  count = local.is_aws ? 1 : 0
  vpc_id = aws_vpc.main[0].id
  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = aws_internet_gateway.igw[0].id
  }
}

resource "aws_route_table_association" "public" {
  count = local.is_aws ? length(aws_subnet.public) : 0
  subnet_id       = aws_subnet.public[count.index].id
  route_table_id  = aws_route_table.public[count.index].id
}

resource "aws_security_group" "app" {
  count = local.is_aws ? 1 : 0
  name = "${local.prefix}-app-sg"
  vpc_id = aws_vpc.main[0].id

  ingress {
    from_port   = 8000
    to_port     = 8000
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  ingress {
    from_port   = 8501
    to_port     = 8501
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  ingress {
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_security_group" "db" {
  count = local.is_aws ? 1 : 0
  name = "${local.prefix}-db-sg"
  vpc_id = aws_vpc.main[0].id

  ingress {
    from_port       = 5432
    to_port         = 5432
    protocol        = "tcp"
    security_groups = [aws_security_group.app[0].id]
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_db_subnet_group" "pg" {
  count = local.is_aws ? 1 : 0
  name  = "${local.prefix}-db-subnet"

  subnet_ids = aws_subnet.private[*].id
}

resource "aws_db_instance" "pg" {
  count = local.is_aws ? 1 : 0

  identifier      = "${local.prefix}-pg"
  engine          = "postgres"
  engine_version  = "16.3"

  instance_class  = var.db_instance_class
  allocated_storage = 20

  db_name  = var.db_name
  username = var.db_username
  password = var.db_password

  vpc_security_group_ids = [aws_security_group.db[0].id]
  db_subnet_group_name   = aws_db_subnet_group.pg[0].name

  skip_final_snapshot = true
  publicly_accessible = false
}

resource "aws_instance" "app" {
  count = local.is_aws ? 1 : 0
  ami = data.aws_ami.al2023[0].id
  instance_type = var.ec2_instance_type
  key_name = var.ec2_key_name != "" ? var.ec2_key_name : null
  subnet_id = aws_subnet.public[0].id
  vpc_security_group_ids = [aws_security_group.app[0].id]
  associate_public_ip_address = true

  root_block_device {
    volume_size = 30
    volume_type = "gp3"
    encrypted = true
  }

  user_data = <<-EOF
    #!/bin/bash
    yum update -y && yum install -y docker git
    systemctl enable docker && systemctl start docker
    curl -SL https://github.com/docker/compose/releases/latest/download/docker-compose-linux-x86_64 -o /usr/local/bin/docker-compose
    chmod +x /usr/local/bin/docker-compose
    EOF
  tags = { Name = "${local.prefix}-app" }
}

resource "aws_eip" "app" {
  count = local.is_aws ? 1 : 0
  instance = aws_instance.app[0].id
  domain   = "vpc"
}
