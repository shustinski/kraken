"""Wire format for server-side file preparation followed by an optional download."""

from collections.abc import Callable

FileProgress = Callable[[int, int, str], None]
# A sequence of newline-delimited JSON progress records. The final result is
# the exact byte count of the ZIP archive that immediately follows the newline.
REVIEW_STREAM = "application/vnd.kraken.review-stream.v1"
