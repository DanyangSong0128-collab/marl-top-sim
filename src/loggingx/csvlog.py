"""CSV logging utilities for experiment tracking.

This module provides utilities for logging experiment metrics to CSV files
with automatic directory creation and header management.
"""

import csv
from pathlib import Path
from typing import Dict, Any, List, Union, Optional


class CsvLogger:
    """Logger for writing experiment metrics to CSV files.
    
    This class handles CSV file creation, header management, and row writing.
    It automatically creates the output directory and adds headers if the file
    doesn't exist.
    
    Attributes:
        out_dir: Output directory for CSV file
        filename: Name of CSV file
        filepath: Full path to CSV file
        fieldnames: Set of field names seen so far
        writer: CSV writer instance
        file_handle: File handle for the CSV file
    """
    
    def __init__(self, out_dir: str, filename: str = "metrics.csv") -> None:
        """Initialize CSV logger.
        
        Args:
            out_dir: Output directory for CSV file
            filename: Name of CSV file (default: "metrics.csv")
        """
        self.out_dir = Path(out_dir)
        self.filename = filename
        self.filepath = self.out_dir / filename
        
        # Create directory if it doesn't exist
        self.out_dir.mkdir(parents=True, exist_ok=True)
        
        # Track fieldnames
        self.fieldnames: Optional[List[str]] = None
        
        # Open file and initialize writer
        self.file_handle = open(self.filepath, "a", newline="")
        self.writer = None
        
        # Check if file exists and read headers
        if self.filepath.exists() and self.filepath.stat().st_size > 0:
            with open(self.filepath, "r") as f:
                reader = csv.DictReader(f)
                self.fieldnames = reader.fieldnames
                if self.fieldnames:
                    self.writer = csv.DictWriter(self.file_handle, fieldnames=self.fieldnames)
    
    def log_row(self, row: Dict[str, Union[float, int, str]]) -> None:
        """Log a single row to the CSV file.
        
        Args:
            row: Dictionary of metric names to values
        """
        # Update fieldnames
        if self.fieldnames is None:
            self.fieldnames = list(row.keys())
            self.writer = csv.DictWriter(self.file_handle, fieldnames=self.fieldnames)
            # Write header if file is new
            self.writer.writeheader()
        else:
            # Add new fields if any
            new_fields = set(row.keys()) - set(self.fieldnames)
            if new_fields:
                self.fieldnames.extend(sorted(new_fields))
                # Reinitialize writer with updated fieldnames
                self.writer = csv.DictWriter(self.file_handle, fieldnames=self.fieldnames)
        
        # Write row (fill missing fields with None)
        row_to_write = {key: row.get(key, None) for key in self.fieldnames}
        self.writer.writerow(row_to_write)
        self.file_handle.flush()
    
    def close(self) -> None:
        """Close the CSV file."""
        if self.file_handle:
            self.file_handle.close()


def write_dictlist(path: Union[str, Path], rows: List[Dict[str, Any]]) -> None:
    """Write a list of dictionaries to a CSV file.
    
    Args:
        path: Path to output CSV file
        rows: List of dictionaries to write
    """
    if not rows:
        return
    
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # Get all fieldnames
    fieldnames = set()
    for row in rows:
        fieldnames.update(row.keys())
    
    fieldnames = sorted(fieldnames)
    
    # Write to CSV
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

