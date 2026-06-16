#include <utility>
#include <algorithm>
#include <cstdlib>
#include "state.hpp"
#include "minimax.hpp"

/*============================================================
 * Move ordering helper
 *
 * Alpha-Beta and PVS prune more effectively when strong moves
 * are searched earlier. This changes only the search order, not
 * the legality of moves.
 *============================================================*/
static int norm_row(int r){
    if(r >= BOARD_H){
        r %= BOARD_H;
    }
    return r;
}

static bool in_board(int r, int c){
    return r >= 0 && r < BOARD_H && c >= 0 && c < BOARD_W;
}

static int safe_piece_at(State* state, int player, int r, int c){
    r = norm_row(r);
    if(player < 0 || player > 1 || !in_board(r, c)){
        return 0;
    }
    return state->piece_at(player, r, c);
}

static int order_piece_value(int piece){
    static const int v[7] = {0, 20, 60, 70, 80, 200, 100000};
    if(piece < 0 || piece > 6){
        return 0;
    }
    return v[piece];
}

static bool is_promotion_move(State* state, const Move& action){
    int r1 = norm_row((int)action.first.first);
    int c1 = (int)action.first.second;
    int r2 = norm_row((int)action.second.first);
    int c2 = (int)action.second.second;

    if(!in_board(r1, c1) || !in_board(r2, c2)){
        return false;
    }

    int mover = state->piece_at(state->player, r1, c1);
    if(mover != 1){
        return false;
    }

    return (state->player == 0 && r2 == 0) ||
           (state->player == 1 && r2 == BOARD_H - 1);
}

static int move_order_score(State* state, const Move& action){
    int self = state->player;
    int opp = 1 - self;

    int r1 = norm_row((int)action.first.first);
    int c1 = (int)action.first.second;
    int r2 = norm_row((int)action.second.first);
    int c2 = (int)action.second.second;

    if(!in_board(r1, c1) || !in_board(r2, c2)){
        return -1000000;
    }

    int mover = safe_piece_at(state, self, r1, c1);
    int captured = safe_piece_at(state, opp, r2, c2);

    int score = 0;

    // Capturing the king is always the most urgent move.
    if(captured == 6){
        score += 900000;
    }

    // MVV-LVA: capture valuable pieces earlier, especially with cheaper pieces.
    if(captured){
        score += 10 * order_piece_value(captured) - order_piece_value(mover);
    }

    // Pawn promotion is usually tactically important.
    if(is_promotion_move(state, action)){
        score += 500;
    }

    // Small tie-breaker: central squares usually give more mobility.
    int center_dist = std::abs(r2 - BOARD_H / 2) + std::abs(c2 - BOARD_W / 2);
    score += 10 - center_dist;

    return score;
}

static void order_actions(State* state){
    std::stable_sort(
        state->legal_actions.begin(),
        state->legal_actions.end(),
        [state](const Move& a, const Move& b){
            return move_order_score(state, a) > move_order_score(state, b);
        }
    );
}

/*
depth <= 0：
進入 quiescence。

每個 quiescence node：
先 evaluate 得到 stand_pat。
再只模擬 capture moves。

如果沒有吃子或 alpha-beta 已經可以剪枝：
直接回傳 stand_pat / alpha。

如果有吃子：
繼續看「我吃你、你吃回來、我再吃回來」。
最後用這條吃子線得到的 score 更新 alpha。

吃子線修正：
避免 AI 在「剛吃到東西、但下一步會被吃回來」的局面太樂觀。
在 depth 到了之後，建立一棵「只包含吃子 move」的小搜尋樹。
*/


/*============================================================
 * Quiescence Search helper
 *
 * When normal search reaches depth 0, continue searching only
 * capture moves until the position becomes quiet.
 *============================================================*/
static bool is_capture_move(State* state, const Move& action){
    int opp = 1 - state->player;
    int r = norm_row((int)action.second.first);
    int c = (int)action.second.second;
    return safe_piece_at(state, opp, r, c) != 0;
}
/*
1. 更新搜尋資訊 nodes / seldepth
2. 檢查 stop
3. 產生 legal_actions
4. 檢查 WIN / DRAW / repetition
5. 把目前局面 push 到 history
6. 先 evaluate 得到 stand_pat
7. 用 stand_pat 更新 alpha 或剪枝
8. 只搜尋 capture moves
9. 遞迴 quiescence
10. 用 score 更新 alpha / beta cutoff
11. pop history
12. 回傳 alpha

Alpha-Beta：
搜尋所有 legal moves。

Quiescence：
只搜尋 capture moves 的 Alpha-Beta。
*/

static int quiescence(
    State *state,
    int alpha,
    int beta,
    GameHistory& history,
    int ply,
    SearchContext& ctx,
    const MMParams& p
){
    ctx.nodes++;

    if(ply > ctx.seldepth){
        ctx.seldepth = ply;
    }

    if(ctx.stop){
        return 0;
    }

    if(state->legal_actions.empty() && state->game_state == UNKNOWN){
        state->get_legal_actions();
    }
    order_actions(state);

    if(state->game_state == WIN){
        return P_MAX - ply;
    }

    if(state->game_state == DRAW){
        return 0;
    }

    int rep_score;
    if(state->check_repetition(history, rep_score)){
        return rep_score;
    }

    order_actions(state);

    history.push(state->hash());

    int stand_pat = state->evaluate(
        p.use_kp_eval,
        p.use_eval_mobility,
        &history
    );

    if(stand_pat >= beta){
        history.pop(state->hash());
        return beta;
    }

    if(stand_pat > alpha){
        alpha = stand_pat;
    }

    for(auto& action : state->legal_actions){
        if(!is_capture_move(state, action)){
            continue;
        }

        State* next = state->next_state(action);
        bool same = next->same_player_as_parent();

        int raw;
        int score;

        if(same){
            raw = quiescence(
                next,
                alpha,
                beta,
                history,
                ply + 1,
                ctx,
                p
            );
            score = raw;
        }else{
            raw = quiescence(
                next,
                -beta,
                -alpha,
                history,
                ply + 1,
                ctx,
                p
            );
            score = -raw;
        }

        delete next;

        if(score >= beta){
            history.pop(state->hash());
            return beta;
        }

        if(score > alpha){
            alpha = score;
        }
    }

    history.pop(state->hash());
    return alpha;
}

/*============================================================
 * MiniMax — eval_ctx
 *
 * Negamax without pruning. Caller manages memory.
 *============================================================*/
int MiniMax::eval_ctx(
    State *state,
    int depth,
    GameHistory& history,
    int ply,
    SearchContext& ctx,
    const MMParams& p
){
    ctx.nodes++;
    if(ply > ctx.seldepth){
        ctx.seldepth = ply;
    }
    if(ctx.stop){
        return 0;
    }

    /* === Lazy move generation (sets game_state) === */
    if(state->legal_actions.empty() && state->game_state == UNKNOWN){
        state->get_legal_actions();
    }
    order_actions(state);

    /* === Terminal / leaf checks === */

    // [ Hackathon TODO 3-1 ]
    // return the score for a winning terminal state
    // Hint: prefer faster wins by using ply.
    if(state->game_state == WIN){
        return P_MAX - ply;//ply代表現在搜尋樹已經往下走了幾步
    }

    if(state->game_state == DRAW){
        return 0;
    }

    /* === Repetition check (game-specific) === */
    int rep_score;
    if(state->check_repetition(history, rep_score)){
        return rep_score;
    }

    order_actions(state);

    history.push(state->hash());

    if(depth <= 0){
        int score = state->evaluate(
            p.use_kp_eval, p.use_eval_mobility, &history
        ); 
        history.pop(state->hash());
        return score;
    }

    /* === Negamax loop === */
    int best_score = M_MAX;

    for(auto& action : state->legal_actions){//把每一個合法 move 都試走一次，看看哪一步最後分數最高
        // [ Hackathon TODO 3-2 ]
        // create the child state after applying action
        State* next = state->next_state(action);

        bool same = next->same_player_as_parent();

        // [Hackathon TODO 3-3]
        // search the child one level deeper
        int raw = eval_ctx(next, depth - 1, history, ply + 1, ctx, p);//對下一個棋盤繼續搜尋

        // [Hackathon TODO 3-4]
        // convert raw to the current player's perspective.
        int score = same ? raw : -raw;//如果下一層換成對手是對手視角的好分數。要變成-raw

        delete next;

        // [ Hackathon TODO 3-5 ]
        // update best_score if this child is better.
        if(score > best_score){
            best_score = score;
        }
    }

    history.pop(state->hash());
    return best_score;
}


/*============================================================
 * MiniMax — search
 *
 * Iterate legal moves, call eval_ctx, return SearchResult.
 *============================================================*/
SearchResult MiniMax::search(
    State *state,
    int depth,
    GameHistory& history,
    SearchContext& ctx
){
    ctx.reset();
    MMParams p = MMParams::from_map(ctx.params);
    SearchResult result;
    result.depth = depth;

    if(!state->legal_actions.size()){
        state->get_legal_actions();
    }
    order_actions(state);

    int best_score = M_MAX - 10;
    int move_index = 0;
    int total_moves = (int)state->legal_actions.size();

    for(auto& action : state->legal_actions){//在最外層真的選出「我要走哪一步」
        /* [ Hackathon TODO 4-1 ]
         * search this move like TODO 3, but starting from the root */

        State* next = state->next_state(action);

        bool same = next->same_player_as_parent();

        int raw = eval_ctx(next, depth - 1, history, 1, ctx, p);

        int score = same ? raw : -raw;

        delete next;

        if(score > best_score){
            // [ Hackathon TODO 4-2 ]
            // keep this move if it is the best so far
            best_score = score;
            result.best_move = action;

            if(p.report_partial && ctx.on_root_update){
               ctx.on_root_update({result.best_move, best_score, depth, move_index + 1, total_moves});
            }
        }  

        move_index++;
    }

    // [ Hackathon TODO 4-3 ]
    // update result and return
    result.score = best_score;
    result.nodes = ctx.nodes;
    result.seldepth = ctx.seldepth;
    result.pv = {result.best_move};

    return result;
}

/*============================================================
 * AlphaBeta — eval_ctx
 *
 * Negamax with alpha-beta pruning.
 *============================================================*/
int AlphaBeta::eval_ctx(
    State *state,
    int depth,
    int alpha,
    int beta,
    GameHistory& history,
    int ply,
    SearchContext& ctx,
    const MMParams& p
){
    ctx.nodes++;

    if(ply > ctx.seldepth){
        ctx.seldepth = ply;
    }

    if(ctx.stop){
        return 0;
    }

    if(state->legal_actions.empty() && state->game_state == UNKNOWN){
        state->get_legal_actions();
    }
    order_actions(state);

    if(state->game_state == WIN){
        return P_MAX - ply;
    }

    if(state->game_state == DRAW){
        return 0;
    }

    int rep_score;
    if(state->check_repetition(history, rep_score)){
        return rep_score;
    }


    if(depth <= 0 && p.use_quiescence){//modify for q
        return quiescence(state, alpha, beta, history, ply, ctx, p);
    }

    order_actions(state);

    history.push(state->hash());

    if(depth <= 0){
        int score = state->evaluate(
            p.use_kp_eval,
            p.use_eval_mobility,
            &history
        );

        history.pop(state->hash());
        return score;
    }
    int best_score = M_MAX;

    for(auto& action : state->legal_actions){
        State* next = state->next_state(action);

        bool same = next->same_player_as_parent();

        int raw;
        int score;

        if(same){
            raw = AlphaBeta::eval_ctx(
                next,
                depth - 1,
                alpha,
                beta,
                history,
                ply + 1,
                ctx,
                p
            );

            score = raw;
        }else{
            raw = AlphaBeta::eval_ctx(
                next,
                depth - 1,
                -beta,
                -alpha,
                history,
                ply + 1,
                ctx,
                p
            );

            score = -raw;
        }

        delete next;

        if(score > best_score){
            best_score = score;
        }

        if(best_score > alpha){
            alpha = best_score;
        }

        if(alpha >= beta){
            break;
        }
    }

    history.pop(state->hash());
    return best_score;
}


/*============================================================
 * AlphaBeta — search
 *
 * Root search with alpha-beta pruning.
 *============================================================*/
//TODO 5
SearchResult AlphaBeta::search(
    State *state,
    int depth,
    GameHistory& history,
    SearchContext& ctx
){
    ctx.reset();

    MMParams p = MMParams::from_map(ctx.params);

    SearchResult result;
    result.depth = depth;

    if(state->legal_actions.empty()){
        state->get_legal_actions();
    }
    order_actions(state);

    int alpha = M_MAX;
    int beta = P_MAX;

    int best_score = M_MAX - 10;

    int move_index = 0;
    int total_moves = (int)state->legal_actions.size();

    for(auto& action : state->legal_actions){
        State* next = state->next_state(action);

        bool same = next->same_player_as_parent();

        int raw;
        int score;

        if(same){
            raw = AlphaBeta::eval_ctx(
                next,
                depth - 1,
                alpha,
                beta,
                history,
                1,
                ctx,
                p
            );

            score = raw;
        }else{
            raw = AlphaBeta::eval_ctx(
                next,
                depth - 1,
                -beta,
                -alpha,
                history,
                1,
                ctx,
                p
            );

            score = -raw;
        }

        delete next;

        if(score > best_score){
            best_score = score;
            result.best_move = action;

            if(p.report_partial && ctx.on_root_update){
                ctx.on_root_update({
                    result.best_move,
                    best_score,
                    depth,
                    move_index + 1,
                    total_moves
                });
            }
        }

        if(best_score > alpha){
            alpha = best_score;
        }

        move_index++;
    }

    result.score = best_score;
    result.nodes = ctx.nodes;
    result.seldepth = ctx.seldepth;
    result.pv = {result.best_move};

    return result;
}


/*============================================================
 * AlphaBeta — default_params / param_defs
 *============================================================*/
ParamMap AlphaBeta::default_params(){
    return {
        {"UseKPEval", "true"},
        {"UseEvalMobility", "true"},
        {"ReportPartial", "true"},
        {"UseQuiescence", "true"},
    };
}

std::vector<ParamDef> AlphaBeta::param_defs(){
    return {
        {"UseKPEval", ParamDef::CHECK, "true"},
        {"UseEvalMobility", ParamDef::CHECK, "true"},
        {"ReportPartial", ParamDef::CHECK, "true"},
        {"UseQuiescence", ParamDef::CHECK, "true"},
    };
}

/*============================================================
 * PVS — eval_ctx
 *
 * Principal Variation Search.
 *============================================================*/
int PVS::eval_ctx(
    State *state,
    int depth,
    int alpha,
    int beta,
    GameHistory& history,
    int ply,
    SearchContext& ctx,
    const MMParams& p
){
    ctx.nodes++;

    if(ply > ctx.seldepth){
        ctx.seldepth = ply;
    }

    if(ctx.stop){
        return 0;
    }

    if(state->legal_actions.empty() && state->game_state == UNKNOWN){
        state->get_legal_actions();
    }
    order_actions(state);//move order

    if(state->game_state == WIN){
        return P_MAX - ply;
    }

    if(state->game_state == DRAW){
        return 0;
    }

    int rep_score;
    if(state->check_repetition(history, rep_score)){
        return rep_score;
    }

    if(depth <= 0 && p.use_quiescence){//TODO q
        return quiescence(state, alpha, beta, history, ply, ctx, p);
    }

    order_actions(state);

    history.push(state->hash());

    if(depth <= 0){
        int score = state->evaluate(
            p.use_kp_eval,
            p.use_eval_mobility,
            &history
        );

        history.pop(state->hash());
        return score;
    }

    int best_score = M_MAX;
    bool first_child = true;

    for(auto& action : state->legal_actions){
        State* next = state->next_state(action);

        bool same = next->same_player_as_parent();

        int raw;
        int score;

        if(first_child){
            if(same){
                raw = PVS::eval_ctx(
                    next,
                    depth - 1,
                    alpha,
                    beta,
                    history,
                    ply + 1,
                    ctx,
                    p
                );
                score = raw;
            }else{
                raw = PVS::eval_ctx(
                    next,
                    depth - 1,
                    -beta,
                    -alpha,
                    history,
                    ply + 1,
                    ctx,
                    p
                );
                score = -raw;
            }

            first_child = false;
        }else{
            if(same){
                raw = PVS::eval_ctx(
                    next,
                    depth - 1,
                    alpha,
                    alpha + 1,
                    history,
                    ply + 1,
                    ctx,
                    p
                );
                score = raw;

                if(score > alpha && score < beta){
                    score = PVS::eval_ctx(
                        next,
                        depth - 1,
                        score,
                        beta,
                        history,
                        ply + 1,
                        ctx,
                        p
                    );
                }
            }else{
                raw = PVS::eval_ctx(
                    next,
                    depth - 1,
                    -alpha - 1,
                    -alpha,
                    history,
                    ply + 1,
                    ctx,
                    p
                );
                score = -raw;

                if(score > alpha && score < beta){
                    raw = PVS::eval_ctx(
                        next,
                        depth - 1,
                        -beta,
                        -score,
                        history,
                        ply + 1,
                        ctx,
                        p
                    );
                    score = -raw;
                }
            }
        }

        delete next;

        if(score > best_score){
            best_score = score;
        }

        if(best_score > alpha){
            alpha = best_score;
        }

        if(alpha >= beta){
            break;
        }
    }

    history.pop(state->hash());
    return best_score;
}

/*============================================================
 * PVS — search
 *
 * Root search with Principal Variation Search.
 *============================================================*/
SearchResult PVS::search(
    State *state,
    int depth,
    GameHistory& history,
    SearchContext& ctx
){
    ctx.reset();

    MMParams p = MMParams::from_map(ctx.params);

    SearchResult result;
    result.depth = depth;

    if(state->legal_actions.empty()){
        state->get_legal_actions();
    }
    order_actions(state);

    int alpha = M_MAX;
    int beta = P_MAX;
    int best_score = M_MAX - 10;

    int move_index = 0;
    int total_moves = (int)state->legal_actions.size();

    bool first_child = true;

    for(auto& action : state->legal_actions){
        State* next = state->next_state(action);

        bool same = next->same_player_as_parent();

        int raw;
        int score;

        if(first_child){
            if(same){
                raw = PVS::eval_ctx(
                    next,
                    depth - 1,
                    alpha,
                    beta,
                    history,
                    1,
                    ctx,
                    p
                );
                score = raw;
            }else{
                raw = PVS::eval_ctx(
                    next,
                    depth - 1,
                    -beta,
                    -alpha,
                    history,
                    1,
                    ctx,
                    p
                );
                score = -raw;
            }

            first_child = false;
        }else{
            if(same){
                raw = PVS::eval_ctx(
                    next,
                    depth - 1,
                    alpha,
                    alpha + 1,
                    history,
                    1,
                    ctx,
                    p
                );
                score = raw;

                if(score > alpha && score < beta){
                    score = PVS::eval_ctx(
                        next,
                        depth - 1,
                        score,
                        beta,
                        history,
                        1,
                        ctx,
                        p
                    );
                }
            }else{
                raw = PVS::eval_ctx(
                    next,
                    depth - 1,
                    -alpha - 1,
                    -alpha,
                    history,
                    1,
                    ctx,
                    p
                );
                score = -raw;

                if(score > alpha && score < beta){
                    raw = PVS::eval_ctx(
                        next,
                        depth - 1,
                        -beta,
                        -score,
                        history,
                        1,
                        ctx,
                        p
                    );
                    score = -raw;
                }
            }
        }

        delete next;

        if(score > best_score){
            best_score = score;
            result.best_move = action;

            if(p.report_partial && ctx.on_root_update){
                ctx.on_root_update({
                    result.best_move,
                    best_score,
                    depth,
                    move_index + 1,
                    total_moves
                });
            }
        }

        if(best_score > alpha){
            alpha = best_score;
        }

        move_index++;
    }

    result.score = best_score;
    result.nodes = ctx.nodes;
    result.seldepth = ctx.seldepth;
    result.pv = {result.best_move};

    return result;
}

/*============================================================
 * PVS — default_params / param_defs
 *============================================================*/
ParamMap PVS::default_params(){
    return {
        {"UseKPEval", "true"},
        {"UseEvalMobility", "true"},
        {"ReportPartial", "true"},
        {"UseQuiescence", "true"},//TODO q
    };
}

std::vector<ParamDef> PVS::param_defs(){
    return {
        {"UseKPEval", ParamDef::CHECK, "true"},
        {"UseEvalMobility", ParamDef::CHECK, "true"},
        {"ReportPartial", ParamDef::CHECK, "true"},
        {"UseQuiescence", ParamDef::CHECK, "true"},
        
    };
}

/*============================================================
 * MiniMax — default_params / param_defs
 *============================================================*/
ParamMap MiniMax::default_params(){
    return {
        {"UseKPEval", "true"},
        {"UseEvalMobility", "true"},
        {"ReportPartial", "true"},
    };
}

std::vector<ParamDef> MiniMax::param_defs(){
    return {
        {"UseKPEval", ParamDef::CHECK, "true"},
        {"UseEvalMobility", ParamDef::CHECK, "true"},
        {"ReportPartial", ParamDef::CHECK, "true"},
    };
}
