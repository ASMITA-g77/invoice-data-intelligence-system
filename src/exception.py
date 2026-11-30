
import sys


class CustomException(Exception):
    def __init__(self, message, error_detail=None):
        super().__init__(message)

        if error_detail is None:
            error_detail = sys

        _, _, exc_tb = error_detail.exc_info()

        if exc_tb is not None:
            filename = exc_tb.tb_frame.f_code.co_filename
            line_number = exc_tb.tb_lineno

            self.message = (
                f"{message} | "
                f"File: {filename} | "
                f"Line: {line_number}"
            )
        else:
            self.message = str(message)

    def __str__(self):
        return self.message
