# Analyst Playbooks

## Playbook: Medium-risk verification

1. Require MFA challenge.
2. Confirm the device and location with the user if possible.
3. Monitor for password or MFA changes during the session.

## Playbook: High-risk account recovery

1. Force a password reset.
2. Invalidate active sessions.
3. Review the last account changes.

## Playbook: Critical-risk containment

1. Temporarily lock the account.
2. Escalate to an analyst when administrative changes or MFA disable attempts are present.
3. Restore access only after verified ownership checks.

