---
name: dependency-and-tls
description: Errors or timeouts on calls between services or to an outside provider. Handshake failures, errors returned by the other side, or requests timing out while waiting for a dependency.
---
# Dependency and TLS failures

## Checklist
1. `search_logs` at ERROR on the alerting service. Which dependency do the errors name, and how do calls fail: a handshake failure, a timeout, or an error status from the other side?
2. Check certificates: `run_readonly_command` with `cert-info SERVICE`, or the `cert_days_left` metric. An expired certificate shows zero days or fewer.
3. `list_deploys` and `get_deploy`: did a deploy shorten the timeout on calls to that dependency?
4. Is the dependency one of this system's services (api, db, cache, queue)? If not, it is outside the system.

## Telling causes apart
- Handshake failures, and the certificate has expired: renew the certificate on the service it belongs to.
- Timeouts to a dependency right after a deploy shortened that timeout below what the dependency normally takes: roll the deploy back. The timeout is too short; the dependency is not down.
- A dependency outside this system returns errors or does not answer, and nothing changed here: an outside outage. Nothing in this system can fix it. Use the category `external_outage`, name the dependency, propose no fix, and let a human contact its owner.

## Signals that mislead
- Retries and slow requests in the caller are a consequence; look for the first failing call.
- A certificate that expires soon but has not expired yet is not the cause.

## Fix and verify
- Expired certificate: `renew_cert` on that service.
- Shortened timeout: `rollback_deploy` on the deploy that shortened it.
- After the fix, the alert metric must stay within the threshold for the whole verify window.

## Escalate when
- The failing dependency is outside the system, or the fix did not clear the alert.
