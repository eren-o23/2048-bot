const assert = require('assert');
const G = require('./game.js');

const B = rows => Uint8Array.from(rows.flat());

// left: [2,2,2,2] -> [4,4,_,_], 8 points; [2,_,2,4] -> [4,4,_,_], 4 points
let m = G.move(B([[1, 1, 1, 1], [1, 0, 1, 2], [0, 0, 0, 0], [0, 0, 0, 0]]), 0);
assert.deepStrictEqual([...m.board.slice(0, 8)], [2, 2, 0, 0, 2, 2, 0, 0]);
assert.strictEqual(m.score, 12);

// right and down mirror left and up
m = G.move(B([[1, 1, 0, 2], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]), 1);
assert.deepStrictEqual([...m.board.slice(0, 4)], [0, 0, 2, 2]);
m = G.move(B([[1, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0], [0, 0, 0, 0]]), 3);
assert.deepStrictEqual([m.board[0], m.board[4], m.board[8], m.board[12]], [0, 0, 2, 2]);
m = G.move(B([[0, 0, 0, 0], [3, 0, 0, 0], [0, 0, 0, 0], [3, 0, 0, 0]]), 2);
assert.deepStrictEqual([m.board[0], m.board[4]], [4, 0]);

// no-op move returns null
assert.strictEqual(G.move(B([[1, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]), 0), null);

// spawn fills exactly one empty cell with a 2 or 4
const s = G.spawn(new Uint8Array(16));
assert.strictEqual(s.filter(x => x).length, 1);
assert.ok([1, 2].includes(s.find(x => x)));

console.log('ok');
