# Internal Policies

## Suspicious login handling

If a login is medium risk, require MFA unless a stronger action is required by a hard constraint. If the login is high risk, force a password reset unless the case warrants a temporary lock.

## MFA escalation policy

Any attempt to disable MFA after a suspicious login must be treated as a severe signal and cannot result in an allow decision. Analyst escalation is preferred if the account also touches sensitive settings.

## Lock versus reset policy

Use `temporary_lock` when impossible travel and VPN or Tor are both present, or when the event already includes a post-login sensitive action attempt. Use `force_password_reset` when the user can likely recover without an analyst.

