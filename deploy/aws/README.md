# AWS GPU desktop deployment — existing Faraday model

This deployment runs the **existing, pinned standalone simulator** in a remote desktop on an AWS GPU instance. It does not modify the solver, physics, numerical method, or granular model.

## Execution boundary (must remain explicit)

- Navier–Stokes: the existing C++/WebAssembly solver, executed on the CPU.
- Granular model: the existing JavaScript implementation, executed on the CPU.
- Rendering: the existing WebGL path; the Amazon DCV Linux X11 console session has direct access to the attached NVIDIA GPU for supported hardware-accelerated OpenGL operations. Chrome must still report hardware acceleration for this to be effective.
- No CUDA/WebGPU solver, GPU granular solver, or GPU compute acceleration is included in this deployment.

The initial default is EC2 `g5.xlarge` with an AWS Deep Learning Base GPU AMI (NVIDIA driver included), Amazon DCV, and a browser desktop. AWS G5 uses an NVIDIA A10G GPU. The template configures an X11 console session; it does not configure DCV virtual-session GPU sharing. This is a remote desktop host, not a solver port.

## Requirements

1. An AWS account with permission to create EC2, IAM roles/instance profiles, security groups, and CloudFormation stacks.
2. AWS CLI v2 configured for the target account.
3. A VPC with a **public subnet** and an Internet Gateway route. The template does not create or change your VPC.
4. Your public IPv4 address in CIDR notation (normally `x.x.x.x/32`).
5. EC2 G5 capacity and quota in the selected region. The template defaults to `ap-southeast-2`; GPU instance availability and quota are controlled by AWS and must be confirmed in the account.

No SSH ingress is opened. The instance is managed through AWS Systems Manager. DCV TCP/8443 is restricted to `AllowedClientCidr`.

## Deploy

From the repository root:

```bash
export AWS_REGION=ap-southeast-2
export STACK_NAME=faraday-existing-model
export ALLOWED_CIDR="$(curl -4fsS https://checkip.amazonaws.com)/32"

VPC_ID="$(aws ec2 describe-vpcs --region "$AWS_REGION" \
  --filters Name=isDefault,Values=true \
  --query 'Vpcs[0].VpcId' --output text)"

SUBNET_ID="$(aws ec2 describe-subnets --region "$AWS_REGION" \
  --filters Name=vpc-id,Values="$VPC_ID" Name=default-for-az,Values=true \
  --query 'Subnets[0].SubnetId' --output text)"

test "$VPC_ID" != "None" && test "$SUBNET_ID" != "None"
aws cloudformation validate-template --region "$AWS_REGION" \
  --template-body file://deploy/aws/faraday-gpu-desktop.yaml

aws cloudformation deploy --region "$AWS_REGION" \
  --stack-name "$STACK_NAME" \
  --template-file deploy/aws/faraday-gpu-desktop.yaml \
  --parameter-overrides VpcId="$VPC_ID" SubnetId="$SUBNET_ID" \
    AllowedClientCidr="$ALLOWED_CIDR" InstanceType=g5.xlarge \
  --capabilities CAPABILITY_IAM
```

If the account has no default VPC/public subnet, create or select a suitable VPC and public subnet, then pass their IDs. Do not broaden the DCV ingress range to make deployment easier.

CloudFormation `CREATE_COMPLETE` confirms resource creation only; it does not wait for the user-data bootstrap to finish. Bootstrap installs the desktop, DCV server/web viewer, NVIDIA X11 configuration, and the exact standalone simulator from source commit `6dfea3deacb8e9fd245cd81e12a83b9e267f06f8`. Do not proceed until Systems Manager reports the node online and `/var/log/faraday-bootstrap.complete` exists.

## First connection

1. Wait for the stack to reach `CREATE_COMPLETE`.
2. Open **AWS Systems Manager → Fleet Manager → Managed nodes** and select the instance ID from the stack output. The node must be online.
3. Start a Session Manager terminal and run:

   ```bash
   sudo test -f /var/log/faraday-bootstrap.complete
   sudo cat /opt/faraday/DEPLOYMENT-STATUS.txt
   sudo passwd ec2-user
   sudo dcv list-sessions
   sudo nvidia-smi
   ```

   Set a strong, unique Linux password when prompted. Do not put the password in CloudFormation parameters, shell history, or this repository.
4. Open the stack output `DcvUrl` in a browser. Accept the initial self-signed certificate warning only after confirming that the hostname matches this stack's `PublicDnsName`.
5. Sign in as `ec2-user` using the password you set. The automatic console session should open the Faraday simulator in Chrome.

If the instance is not online in Systems Manager, inspect EC2 system status checks and `/var/log/faraday-bootstrap.log` using the EC2 console's serial/system log facilities. Do not report the deployment as ready until the bootstrap is complete, the DCV session is connectable, and `nvidia-smi` works.

## Verify the actual simulator

Inside the remote desktop:

- Confirm the app title and controls load from the standalone file.
- Start the existing 3D simulation and verify the existing solver status/diagnostics.
- Confirm the granular layer animates and the surface remains solver-driven.
- In Chrome, open `chrome://gpu` and inspect WebGL/graphics feature status. The remote desktop GPU is being used only if Chrome reports hardware acceleration and the session is actually using the NVIDIA device.
- In the SSM terminal, inspect `sudo cat /var/log/Xorg.0.log` for NVIDIA driver initialization and run `sudo nvidia-smi` while the browser is open.
- Use `nvidia-smi` from the SSM terminal to confirm the GPU driver/device. This alone does not prove that the simulator's solver uses the GPU.

A successful EC2/DCV connection is a deployment check, not proof of physical-model validity or solver correctness. Existing project acceptance checks still apply.

## Costs and shutdown

A running G5 instance, EBS volume, and data transfer incur AWS charges. The instance continues to incur compute charges while idle. Stop the instance when not in use; terminate the CloudFormation stack when the environment is no longer needed. Terminating the stack terminates this instance and its root volume.

To stop it without deleting the stack:

```bash
INSTANCE_ID="$(aws cloudformation describe-stacks --region "$AWS_REGION" \
  --stack-name "$STACK_NAME" \
  --query "Stacks[0].Outputs[?OutputKey=='InstanceId'].OutputValue | [0]" --output text)"
aws ec2 stop-instances --region "$AWS_REGION" --instance-ids "$INSTANCE_ID"
```

To remove the environment:

```bash
aws cloudformation delete-stack --region "$AWS_REGION" --stack-name "$STACK_NAME"
aws cloudformation wait stack-delete-complete --region "$AWS_REGION" --stack-name "$STACK_NAME"
```

## Later GPU-compute phase (not part of this deployment)

Only after this existing-model deployment is working should we design a separate GPU solver. That work must define the governing equations, discrete operators, boundary/free-surface treatment, precision policy, stability/CFL controls, conservation properties, CPU/GPU parity cases, and performance measurements. The CPU solver remains the reference until the GPU implementation passes those checks.
