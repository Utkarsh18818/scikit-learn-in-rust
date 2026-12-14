//! A small, deterministic example of scoring before updating a streaming model.
//! Run with cargo run --locked --example prequential_lesson.

const BLOCK: usize = 16;
const CHANGE: usize = 32;
const ROWS: usize = 96;
const RATE: f64 = 0.2;

#[derive(Debug, Default)]
struct Errors {
    #[cfg(test)]
    first_scored: Option<(f64, f64)>,
    count: usize,
    online: f64,
    frozen: f64,
    last: f64,
}

impl Errors {
    fn score(&mut self, target: f64, online: f64, frozen: f64, last: f64) {
        #[cfg(test)]
        self.first_scored.get_or_insert((online, target));
        self.count += 1;
        self.online += (target - online).powi(2);
        self.frozen += (target - frozen).powi(2);
        self.last += (target - last).powi(2);
    }

    fn rmse(&self) -> [f64; 3] {
        [self.online, self.frozen, self.last].map(|sum| (sum / self.count as f64).sqrt())
    }
}

fn experiment() -> Vec<Errors> {
    let mut blocks: Vec<Errors> = (0..ROWS / BLOCK).map(|_| Errors::default()).collect();
    let mut weight = 1.0;
    let mut previous = None;
    for i in 0..ROWS {
        let x = 1.0 + (i % 4) as f64 * 0.1;
        let target = if i < CHANGE { x } else { -x };
        let prediction = weight * x;
        // All three baselines use the same rows; the first has no previous value.
        if let Some(last) = previous {
            blocks[i / BLOCK].score(target, prediction, x, last);
        }
        // The target becomes available only after the prediction has been scored.
        weight += RATE * (target - prediction) * x;
        previous = Some(target);
    }
    blocks
}

fn main() {
    println!("rows       online  frozen  last");
    for (i, errors) in experiment().iter().enumerate() {
        let [online, frozen, last] = errors.rmse();
        println!(
            "{:02}–{:02}      {:.4}  {:.4}  {:.4}",
            i * BLOCK,
            (i + 1) * BLOCK - 1,
            online,
            frozen,
            last
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scores_the_change_before_learning() {
        let blocks = experiment();
        assert_eq!(blocks[0].count, BLOCK - 1);
        assert_eq!(blocks[2].count, BLOCK);
        // Row 32 still uses the old weight when the target flips sign.
        assert_eq!(blocks[2].first_scored, Some((1.0, -1.0)));
        assert!(blocks[2].online >= 4.0);
        assert_eq!(blocks[0].rmse()[0], 0.0);
        assert!(blocks[2].rmse()[0] < blocks[2].rmse()[1]);
        assert!(blocks[3].rmse()[0] < blocks[2].rmse()[0]);
    }
}
