"""
scheduler.py
Runs the pipeline_update.py script on a schedule.
Designed to run as a persistent process in Docker.
"""

import schedule
import time
import logging
import config
from pipeline import run_full_pipeline

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - SCHEDULER - %(message)s'
)
logger = logging.getLogger(__name__)

def job():
    logger.info("⏰ Triggering scheduled pipeline update...")
    success = run_full_pipeline()
    if success:
        logger.info("✅ Scheduled job completed successfully.")
    else:
        logger.error("❌ Scheduled job failed.")

def main():
    logger.info("⏳ Scheduler initiated.")
    
    # --- Schedule Configuration ---
    # Run every Sunday at 3:00 AM
    schedule.every().sunday.at("03:00").do(job)
    
    # FOR TESTING: Uncomment the line below to run every 10 minutes
    # schedule.every(10).minutes.do(job)
    
    logger.info("📅 Schedule set: Every Sunday at 03:00 AM")
    
    # Keep the script running
    while True:
        schedule.run_pending()
        time.sleep(60) # Check every minute

if __name__ == "__main__":
    # Optional: Run once on startup to ensure data exists?
    # run_full_pipeline() 
    main()