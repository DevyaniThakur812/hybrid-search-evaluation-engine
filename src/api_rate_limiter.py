import time

from google.genai import errors

MIN_INTERVAL = 4.5
next_request_at = 0.0


def rate_limited_generate(client, *args, **kwargs):

    global next_request_at

    for attempt in range(4):

        wait = next_request_at - time.monotonic()

        if wait > 0:
            time.sleep(wait)

        next_request_at = time.monotonic() + MIN_INTERVAL

        try:
            return client.models.generate_content(
                *args, **kwargs
            )

        except errors.APIError as error:

            if attempt == 3:
                raise

            if (
                error.code == 429
                and "per minute" in str(error).lower()
            ):
                delay = 65

            elif error.code in [500, 502, 503, 504]:
                delay = 10 * (2 ** attempt)

            else:
                raise

            print(
                f"API error {error.code}. "
                f"Retrying in {delay} seconds..."
            )

            time.sleep(delay)
